use super::backend::ComputeBackend;
use std::path::Path;
use std::sync::Mutex;

use cohere_transcribe_wgpu::{
    AudioInput, Backend as CohereBackend, DeviceSelector, Language, LoadOptions, LoadScope,
    TimestampMode, TranscribeOptions, Transcriber, TranscriptMode,
};

use crate::diagnostics::trace_log;
use crate::engine::{
    AlignedToken, AsrEngine, EngineError, StopReason, TranscribeRequest, Transcript,
};

/// Cohere Transcribe 2.0 的转写适配器。
///
/// 引擎直接读官方 safetensors 目录（`model.safetensors` / `tokenizer.json` /
/// `alignment_tokenizer/tokenizer.json` / `config.json` / `processor_config.json`），
/// 缺哪个文件由它自己报错；这里只管选后端与把参数翻译成它认识的样子。
pub(super) struct CohereAsrAdapter {
    inner: Mutex<Transcriber>,
    device_desc: String,

    /// 清洗模式是**每次调用**的参数（不像 Fluid 那样只能加载时定）。
    clean_mode: bool,

    /// 是否需要 Cohere 自带的词级时间轴（外挂外部对齐器时跳过内部对齐头，省显存且提速）。
    native_timestamps: bool,
}

impl CohereAsrAdapter {
    pub(super) fn load(
        model_dir: &Path,
        backend: ComputeBackend,
        clean_mode: bool,
        native_timestamps: bool,
    ) -> Result<Self, EngineError> {
        let pinned = super::device::device_pinned();
        let scope = if native_timestamps {
            LoadScope::Full
        } else {
            LoadScope::NoTimestamps
        };
        let options = |b: CohereBackend| LoadOptions::new().with_backend(b).with_scope(scope);

        let inner = match (backend, pinned) {
            (ComputeBackend::Cpu, _) => Transcriber::load(model_dir, options(CohereBackend::Cpu)),
            (ComputeBackend::Gpu, _) | (ComputeBackend::Auto, true) => {
                // 钉了设备（或显式要 GPU）就点名指定：起不来要如实报错，
                // 不替用户改主意。ONEASR_DEVICE=cpu 是唯一例外——上游的
                // 选择器没有 CPU 这一档，由 device.rs 翻译成「走 CPU 引擎」。
                match super::device::cohere_device_from_env()? {
                    super::device::CohereDevice::Cpu => {
                        Transcriber::load(model_dir, options(CohereBackend::Cpu))
                    }
                    super::device::CohereDevice::Gpu(selector) => {
                        Transcriber::load(model_dir, options(CohereBackend::Gpu(selector)))
                    }
                }
            }
            (ComputeBackend::Auto, false) => {
                // 没钉设备：先试 GPU，失败再回落 CPU。
                // 这里不用引擎自带的 `Backend::Auto`：它把 GPU 的**任何**错误都吞掉
                // 回落 CPU（cohere 的 api.rs::load 里是 `Err(_)`），首错原因就丢了，
                // 用户只看到「怎么跑得这么慢」。自己分派，失败原因才留得住。
                match Transcriber::load(
                    model_dir,
                    options(CohereBackend::Gpu(DeviceSelector::Auto)),
                ) {
                    Ok(inner) => Ok(inner),
                    Err(e) => {
                        trace_log(format!(
                            "cohere gpu load failed ({e:#}), falling back to cpu"
                        ));
                        Transcriber::load(model_dir, options(CohereBackend::Cpu))
                    }
                }
            }
        };

        inner
            .map(|inner| Self {
                device_desc: inner.device_description(),
                inner: Mutex::new(inner),
                clean_mode,
                native_timestamps,
            })
            .map_err(|e| EngineError::new(format!("{e:#}")))
    }

    pub(super) fn device_description(&self) -> &str {
        &self.device_desc
    }
}

/// 翻译成引擎认识的参数。
fn options_for(
    req: TranscribeRequest<'_>,
    clean_mode: bool,
    native_timestamps: bool,
) -> TranscribeOptions {
    let ts_mode = if native_timestamps {
        TimestampMode::Word
    } else {
        TimestampMode::None
    };
    let mut opts = TranscribeOptions::default().with_timestamps(ts_mode);

    // 语言：auto（或空）= 让模型自己检测。注意引擎的默认是**英语**，
    // 想自动检测必须显式传 None，否则中文音频会被按英语转。
    let raw = req.language.trim();
    let language = if raw.is_empty() || crate::lang::is_auto_language(raw) {
        None
    } else {
        Language::from_code(&crate::lang::to_lang_key(raw))
    };
    // 认不出的语种也交给模型检测，而不是悄悄按英语转。
    opts = opts.with_language(language);

    if clean_mode {
        opts = opts.with_mode(TranscriptMode::Clean);
    }
    opts
}

fn transcript_from(out: cohere_transcribe_wgpu::Transcript) -> Transcript {
    // 对齐头没能定位的词，引擎会单列在 unaligned_words 里。这些词没有
    // 时间戳，管线会判定「词没盖住文本」并把整段退回成一个词的时间轴——
    // 用户看到的是粗时间轴，日志里得留一条痕迹说明原因。
    if !out.unaligned_words.is_empty() || out.alignment_error.is_some() {
        trace_log(format!(
            "cohere alignment: {} word(s) without timestamps{}",
            out.unaligned_words.len(),
            out.alignment_error
                .as_deref()
                .map(|e| format!(" ({e})"))
                .unwrap_or_default()
        ));
    }
    let words: Option<Vec<AlignedToken>> = out.words.map(|ws| {
        ws.iter()
            .map(|w| AlignedToken {
                text: w.word.clone(),
                start_sec: w.start_s,
                end_sec: w.end_s,
            })
            .collect()
    });
    Transcript {
        text: out.text.clone(),
        raw_output: out.text,
        // 引擎不回报停止原因：它的重复保护在解码器内部（RepetitionGuard）。
        stop_reason: StopReason::Eos,
        words,
        // 模型会检测语种但不回报标签，没有可填的语种。
        detected_language: None,
    }
}

impl AsrEngine for CohereAsrAdapter {
    fn transcribe(&self, req: TranscribeRequest<'_>) -> Result<Transcript, EngineError> {
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| EngineError::new(crate::i18n::t(crate::i18n::ERR_IO)))?;
        let options = options_for(req, self.clean_mode, self.native_timestamps);
        inner
            .transcribe(AudioInput::Path(req.wav), &options)
            .map(transcript_from)
            .map_err(|e| EngineError::new(format!("{e:#}")))
    }
}

#[cfg(test)]
mod tests {
    use super::{options_for, transcript_from};
    use crate::engine::{StopReason, TranscribeRequest};
    use cohere_transcribe_wgpu::{Language, TimestampMode, TranscriptMode};

    fn req(language: &str) -> TranscribeRequest<'_> {
        TranscribeRequest {
            wav: std::path::Path::new("x.wav"),
            language,
            max_new_tokens: 0,
            context: None,
        }
    }

    #[test]
    fn auto_language_is_passed_as_none_so_the_model_detects_it() {
        let opts = options_for(req("auto"), false, true);
        assert_eq!(opts.language, None, "auto 必须让模型自己检测");
        assert_eq!(opts.mode, TranscriptMode::Verbatim);
        assert_eq!(opts.timestamps, TimestampMode::Word);
    }

    #[test]
    fn an_empty_language_is_also_auto() {
        assert_eq!(options_for(req("  "), false, true).language, None);
    }

    #[test]
    fn a_known_language_is_passed_through() {
        assert_eq!(
            options_for(req("zh"), false, true).language,
            Some(Language::Zh)
        );
        assert_eq!(
            options_for(req("ja"), false, true).language,
            Some(Language::Ja)
        );
    }

    #[test]
    fn an_unsupported_language_falls_back_to_detection_not_to_english() {
        // 粤语不在它支持的 14 种里：宁可让模型检测，也不要悄悄按英语转。
        assert_eq!(options_for(req("yue"), false, true).language, None);
    }

    #[test]
    fn clean_mode_is_a_per_call_option() {
        assert_eq!(
            options_for(req("zh"), true, true).mode,
            TranscriptMode::Clean
        );
        assert_eq!(
            options_for(req("zh"), false, true).mode,
            TranscriptMode::Verbatim
        );
    }

    #[test]
    fn word_timestamps_follow_native_timestamps_flag() {
        assert_eq!(
            options_for(req("zh"), false, true).timestamps,
            TimestampMode::Word
        );
        assert_eq!(
            options_for(req("zh"), false, false).timestamps,
            TimestampMode::None
        );
    }

    #[test]
    fn the_transcript_carries_the_words_and_no_language() {
        let out = transcript_from(cohere_transcribe_wgpu::Transcript {
            text: "你好世界".into(),
            chunk_texts: vec!["你好世界".into()],
            words: Some(vec![cohere_transcribe_wgpu::WordTimestamp {
                word: "你好".into(),
                start_s: 0.0,
                end_s: 1.5,
            }]),
            unaligned_words: vec![],
            alignment_error: None,
            timings: cohere_transcribe_wgpu::Timings::default(),
        });
        assert_eq!(out.text, "你好世界");
        assert_eq!(out.stop_reason, StopReason::Eos);
        assert_eq!(out.detected_language, None);
        let words = out.words.expect("词级时间戳要带回来");
        assert_eq!(words.len(), 1);
        assert_eq!(words[0].text, "你好");
        assert_eq!(words[0].start_sec, 0.0);
        assert_eq!(words[0].end_sec, 1.5);
    }
}
