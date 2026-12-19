use std::collections::HashMap;
use std::f32::consts::FRAC_1_SQRT_2;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use half::{bf16, f16};
use memmap2::Mmap;
use ndarray::{Array1, Array2, s};
use rayon::prelude::*;
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use serde::Deserialize;
use tokenizers::Tokenizer;

use crate::sentence_boundary::WordTokenDto;
use crate::settings::TuningConfig;

use super::boundary_rules::{
    is_closing_punctuation, is_ja_honorific_prefix_bind, is_ja_name_suffix_bind,
    is_line_start_bound_particle, is_numeric_continuation, is_opening_punctuation, is_split_hai,
    is_split_ja_starter, strip_token,
};
use super::types::SplitReason;
use super::util::spacing_pieces;

const MAX_TOKENS_PER_WINDOW: usize = 510;
const WINDOW_STRIDE: usize = 256;
const MIN_SPAN_NON_WS_CHARS: usize = 6;
const PAUSE_JOINT_GAP_SEC: f64 = 0.9;
const PAUSE_JOINT_SCALE: f32 = 0.32;
const PAUSE_JOINT_FLOOR: f32 = 0.06;
const INTRA_PAUSE_SCALE: f32 = 0.6;
const INTRA_PAUSE_FLOOR: f32 = 0.12;

const SHIFT_FINAL_PARTICLES: &[&str] = &[
    "っ", "ッ", "ー", "ｰ", "ね", "よ", "な", "さ", "わ", "ぞ", "ぜ", "か", "の", "もん", "よね",
    "だよ", "だね", "だな", "かな", "かも", "ねえ", "ねぇ", "なあ", "なぁ",
];

#[derive(Debug, Deserialize)]
struct SatConfig {
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    intermediate_size: usize,
    #[serde(default = "default_layer_norm_eps")]
    layer_norm_eps: f32,
    #[serde(default = "default_pad_token_id")]
    pad_token_id: u32,
    #[serde(default)]
    bos_token_id: u32,
    #[serde(default = "default_eos_token_id")]
    eos_token_id: u32,
    #[serde(default)]
    lookahead: Option<usize>,
    #[serde(default)]
    lookahead_split_layers: Option<usize>,
}

fn default_layer_norm_eps() -> f32 {
    1e-5
}

fn default_pad_token_id() -> u32 {
    1
}

fn default_eos_token_id() -> u32 {
    2
}

struct EncoderLayer {
    q_w_t: Array2<f32>,
    q_b: Array1<f32>,
    k_w_t: Array2<f32>,
    k_b: Array1<f32>,
    v_w_t: Array2<f32>,
    v_b: Array1<f32>,
    attn_out_w_t: Array2<f32>,
    attn_out_b: Array1<f32>,
    attn_ln_w: Array1<f32>,
    attn_ln_b: Array1<f32>,
    ffn_inter_w_t: Array2<f32>,
    ffn_inter_b: Array1<f32>,
    ffn_out_w_t: Array2<f32>,
    ffn_out_b: Array1<f32>,
    out_ln_w: Array1<f32>,
    out_ln_b: Array1<f32>,
}

enum WordEmbeddings {
    Mmap {
        mmap: Mmap,
        byte_offset: usize,
        byte_len: usize,
        dtype: Dtype,
        vocab_size: usize,
        hidden_size: usize,
    },
    #[cfg(test)]
    Owned(Array2<f32>),
}

impl WordEmbeddings {
    fn copy_row(&self, token_id: u32, dst: &mut [f32]) {
        match self {
            WordEmbeddings::Mmap {
                mmap,
                byte_offset,
                byte_len,
                dtype,
                vocab_size,
                hidden_size,
            } => {
                let row = (token_id as usize).min(vocab_size.saturating_sub(1));
                let elem_bytes = match dtype {
                    Dtype::F32 => 4usize,
                    Dtype::F16 | Dtype::BF16 => 2usize,
                    _ => return,
                };
                let row_bytes = hidden_size * elem_bytes;
                let start = byte_offset + row * row_bytes;
                let end = start + row_bytes;
                if end > byte_offset + byte_len {
                    dst.fill(0.0);
                    return;
                }
                let raw = &mmap[start..end];
                decode_slice(raw, *dtype, dst);
            }
            #[cfg(test)]
            WordEmbeddings::Owned(table) => {
                let row = (token_id as usize).min(table.nrows().saturating_sub(1));
                for (d, &v) in dst.iter_mut().zip(table.row(row).iter()) {
                    *d = v;
                }
            }
        }
    }
}

struct SatWeights {
    hidden_size: usize,
    num_heads: usize,
    head_dim: usize,
    layer_norm_eps: f32,
    pad_token_id: u32,
    bos_token_id: u32,
    eos_token_id: u32,
    effective_lookahead: Option<usize>,
    lookahead_layers: usize,
    word_embeddings: WordEmbeddings,
    position_embeddings: Array2<f32>,
    token_type_embedding: Array1<f32>,
    emb_ln_w: Array1<f32>,
    emb_ln_b: Array1<f32>,
    layers: Vec<EncoderLayer>,
    classifier_w: Array1<f32>,
    classifier_b: f32,
}

pub(super) pub(super) struct SatModel {
    tokenizer: Tokenizer,
    weights: SatWeights,
}

impl SatWeights {
    fn forward_window(&self, window_ids: &[u32]) -> Vec<f32> {
        let seq_len = window_ids.len();
        let hidden = self.hidden_size;
        let mut x = Array2::<f32>::zeros((seq_len, hidden));

        let pos_ids = roberta_position_ids(
            window_ids,
            self.pad_token_id,
            self.position_embeddings.nrows(),
        );
        let mut word_buf = vec![0.0f32; hidden];
        for (t, (&tok_id, &pos_id)) in window_ids.iter().zip(pos_ids.iter()).enumerate() {
            self.word_embeddings.copy_row(tok_id, &mut word_buf);
            let pos_row = self.position_embeddings.row(pos_id);
            let mut dst = x.row_mut(t);
            for (((d, &w), &p), &tt) in dst
                .iter_mut()
                .zip(word_buf.iter())
                .zip(pos_row.iter())
                .zip(self.token_type_embedding.iter())
            {
                *d = w + p + tt;
            }
        }
        layer_norm_in_place(&mut x, &self.emb_ln_w, &self.emb_ln_b, self.layer_norm_eps);

        let scale = 1.0 / (self.head_dim as f32).sqrt();
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let lookahead = if layer_idx < self.lookahead_layers {
                self.effective_lookahead
            } else {
                None
            };
            x = self.forward_layer(&x, layer, scale, lookahead);
        }

        let mut logits = Vec::with_capacity(seq_len);
        for row in x.rows() {
            let dot: f32 = row
                .iter()
                .zip(self.classifier_w.iter())
                .map(|(&a, &b)| a * b)
                .sum();
            logits.push(dot + self.classifier_b);
        }
        logits
    }

    fn forward_layer(
        &self,
        x: &Array2<f32>,
        layer: &EncoderLayer,
        scale: f32,
        lookahead: Option<usize>,
    ) -> Array2<f32> {
        let seq_len = x.nrows();
        let hidden = self.hidden_size;
        let head_dim = self.head_dim;

        let mut q = x.dot(&layer.q_w_t);
        add_bias_in_place(&mut q, &layer.q_b);
        let mut k = x.dot(&layer.k_w_t);
        add_bias_in_place(&mut k, &layer.k_b);
        let mut v = x.dot(&layer.v_w_t);
        add_bias_in_place(&mut v, &layer.v_b);

        let mut ctx = Array2::<f32>::zeros((seq_len, hidden));
        for h in 0..self.num_heads {
            let col_start = h * head_dim;
            let col_end = col_start + head_dim;
            let q_h = q.slice(s![.., col_start..col_end]);
            let k_h = k.slice(s![.., col_start..col_end]);
            let v_h = v.slice(s![.., col_start..col_end]);

            let mut scores = q_h.dot(&k_h.t());
            for (i, mut row) in scores.rows_mut().into_iter().enumerate() {
                let valid_end = match lookahead {
                    Some(la) => (i + la + 1).min(seq_len),
                    None => seq_len,
                };
                let mut max_val = f32::NEG_INFINITY;
                for (j, val) in row.iter_mut().enumerate() {
                    if j < valid_end {
                        *val *= scale;
                        if *val > max_val {
                            max_val = *val;
                        }
                    } else {
                        *val = f32::NEG_INFINITY;
                    }
                }
                let mut sum_exp = 0.0f64;
                for val in row.iter_mut() {
                    if val.is_finite() {
                        let e = (*val - max_val).exp();
                        *val = e;
                        sum_exp += f64::from(e);
                    } else {
                        *val = 0.0;
                    }
                }
                if sum_exp > 0.0 {
                    let inv = (1.0 / sum_exp) as f32;
                    for val in row.iter_mut() {
                        *val *= inv;
                    }
                }
            }

            let head_ctx = scores.dot(&v_h);
            ctx.slice_mut(s![.., col_start..col_end]).assign(&head_ctx);
        }

        let mut attn_out = ctx.dot(&layer.attn_out_w_t);
        add_bias_in_place(&mut attn_out, &layer.attn_out_b);
        attn_out += x;
        layer_norm_in_place(
            &mut attn_out,
            &layer.attn_ln_w,
            &layer.attn_ln_b,
            self.layer_norm_eps,
        );

        let mut inter = attn_out.dot(&layer.ffn_inter_w_t);
        add_bias_in_place(&mut inter, &layer.ffn_inter_b);
        for val in inter.iter_mut() {
            *val = gelu(*val);
        }

        let mut ffn_out = inter.dot(&layer.ffn_out_w_t);
        add_bias_in_place(&mut ffn_out, &layer.ffn_out_b);
        ffn_out += &attn_out;
        layer_norm_in_place(
            &mut ffn_out,
            &layer.out_ln_w,
            &layer.out_ln_b,
            self.layer_norm_eps,
        );
        ffn_out
    }

    fn predict_token_probs(&self, token_ids: &[u32]) -> Vec<f32> {
        let total = token_ids.len();
        if total == 0 {
            return Vec::new();
        }
        let windows = compute_windows(total, MAX_TOKENS_PER_WINDOW, WINDOW_STRIDE);
        let mut sum_logits = vec![0.0f64; total];
        let mut counts = vec![0u32; total];
        let mut buf = Vec::with_capacity(MAX_TOKENS_PER_WINDOW + 2);

        for (start, end) in windows {
            buf.clear();
            buf.push(self.bos_token_id);
            buf.extend_from_slice(&token_ids[start..end]);
            buf.push(self.eos_token_id);

            let logits = self.forward_window(&buf);
            let inner = &logits[1..logits.len() - 1];
            for (k, &logit) in inner.iter().enumerate() {
                sum_logits[start + k] += f64::from(logit);
                counts[start + k] += 1;
            }
        }

        sum_logits
            .into_iter()
            .zip(counts)
            .map(|(s, c)| {
                if c == 0 {
                    0.0
                } else {
                    sigmoid((s / f64::from(c)) as f32)
                }
            })
            .collect()
    }
}

impl SatModel {
    fn load(model_dir: &Path) -> Result<Self, String> {
        let config_path = model_dir.join("config.json");
        let weights_path = model_dir.join("model.safetensors");
        let tokenizer_path = model_dir.join("tokenizer.json");

        let config_text = std::fs::read_to_string(&config_path)
            .map_err(|e| format!("failed to read {}: {e}", config_path.display()))?;
        let config: SatConfig = serde_json::from_str(&config_text)
            .map_err(|e| format!("failed to parse {}: {e}", config_path.display()))?;

        if config.num_attention_heads == 0
            || !config
                .hidden_size
                .is_multiple_of(config.num_attention_heads)
        {
            return Err(format!(
                "invalid SaT head config: hidden_size={} num_attention_heads={}",
                config.hidden_size, config.num_attention_heads
            ));
        }

        let mut tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| format!("failed to load {}: {e}", tokenizer_path.display()))?;
        let _ = tokenizer.with_truncation(None);
        tokenizer.with_padding(None);

        let file = File::open(&weights_path)
            .map_err(|e| format!("failed to open {}: {e}", weights_path.display()))?;
        // SAFETY: `model.safetensors` is a read-only local model weights file.
        let mmap = unsafe { Mmap::map(&file) }
            .map_err(|e| format!("failed to mmap {}: {e}", weights_path.display()))?;

        let (
            word_emb_offset,
            word_emb_len,
            word_emb_dtype,
            vocab_size,
            position_embeddings,
            token_type_embedding,
            emb_ln_w,
            emb_ln_b,
            layers,
            classifier_w,
            classifier_b,
        ) = {
            let st = SafeTensors::deserialize(&mmap)
                .map_err(|e| format!("failed to parse {}: {e}", weights_path.display()))?;

            let word_view = st
                .tensor("roberta.embeddings.word_embeddings.weight")
                .map_err(|e| format!("missing word_embeddings: {e}"))?;
            let word_shape = word_view.shape();
            if word_shape.len() != 2 || word_shape[1] != config.hidden_size {
                return Err(format!("unexpected word_embeddings shape: {word_shape:?}"));
            }
            let word_dtype = word_view.dtype();
            if !matches!(word_dtype, Dtype::F32 | Dtype::F16 | Dtype::BF16) {
                return Err(format!("unsupported word_embeddings dtype: {word_dtype:?}"));
            }
            let word_data = word_view.data();
            let base_ptr = mmap.as_ptr() as usize;
            let data_ptr = word_data.as_ptr() as usize;
            if data_ptr < base_ptr || data_ptr + word_data.len() > base_ptr + mmap.len() {
                return Err("word_embeddings slice outside mmap bounds".to_string());
            }
            let word_offset = data_ptr - base_ptr;
            let word_len = word_data.len();
            let vocab = word_shape[0];

            let pos_emb = load_2d(&st, "roberta.embeddings.position_embeddings.weight")?;
            let tok_type_2d = load_2d(&st, "roberta.embeddings.token_type_embeddings.weight")?;
            if tok_type_2d.nrows() == 0 || tok_type_2d.ncols() != config.hidden_size {
                return Err(format!(
                    "unexpected token_type_embeddings shape: {:?}",
                    tok_type_2d.dim()
                ));
            }
            let tok_type_emb = tok_type_2d.row(0).to_owned();
            let emb_ln_w = load_1d(&st, "roberta.embeddings.LayerNorm.weight")?;
            let emb_ln_b = load_1d(&st, "roberta.embeddings.LayerNorm.bias")?;

            let mut layers = Vec::with_capacity(config.num_hidden_layers);
            for l in 0..config.num_hidden_layers {
                let p = format!("roberta.encoder.layer.{l}");
                layers.push(EncoderLayer {
                    q_w_t: load_2d_transposed(&st, &format!("{p}.attention.self.query.weight"))?,
                    q_b: load_1d(&st, &format!("{p}.attention.self.query.bias"))?,
                    k_w_t: load_2d_transposed(&st, &format!("{p}.attention.self.key.weight"))?,
                    k_b: load_1d(&st, &format!("{p}.attention.self.key.bias"))?,
                    v_w_t: load_2d_transposed(&st, &format!("{p}.attention.self.value.weight"))?,
                    v_b: load_1d(&st, &format!("{p}.attention.self.value.bias"))?,
                    attn_out_w_t: load_2d_transposed(
                        &st,
                        &format!("{p}.attention.output.dense.weight"),
                    )?,
                    attn_out_b: load_1d(&st, &format!("{p}.attention.output.dense.bias"))?,
                    attn_ln_w: load_1d(&st, &format!("{p}.attention.output.LayerNorm.weight"))?,
                    attn_ln_b: load_1d(&st, &format!("{p}.attention.output.LayerNorm.bias"))?,
                    ffn_inter_w_t: load_2d_transposed(
                        &st,
                        &format!("{p}.intermediate.dense.weight"),
                    )?,
                    ffn_inter_b: load_1d(&st, &format!("{p}.intermediate.dense.bias"))?,
                    ffn_out_w_t: load_2d_transposed(&st, &format!("{p}.output.dense.weight"))?,
                    ffn_out_b: load_1d(&st, &format!("{p}.output.dense.bias"))?,
                    out_ln_w: load_1d(&st, &format!("{p}.output.LayerNorm.weight"))?,
                    out_ln_b: load_1d(&st, &format!("{p}.output.LayerNorm.bias"))?,
                });
            }

            let cls_w_2d = load_2d(&st, "classifier.weight")?;
            let cls_b_1d = load_1d(&st, "classifier.bias")?;
            if cls_w_2d.nrows() == 0
                || cls_w_2d.ncols() != config.hidden_size
                || cls_b_1d.is_empty()
            {
                return Err("invalid classifier head shape".to_string());
            }
            let classifier_w = cls_w_2d.row(0).to_owned();
            let classifier_b = cls_b_1d[0];

            (
                word_offset,
                word_len,
                word_dtype,
                vocab,
                pos_emb,
                tok_type_emb,
                emb_ln_w,
                emb_ln_b,
                layers,
                classifier_w,
                classifier_b,
            )
        };

        let effective_lookahead = config.lookahead.map(|la| {
            let div = config
                .lookahead_split_layers
                .unwrap_or(config.num_hidden_layers)
                .max(1);
            la / div
        });
        let lookahead_layers = config
            .lookahead_split_layers
            .unwrap_or(config.num_hidden_layers)
            .min(config.num_hidden_layers);

        if config.intermediate_size == 0 {
            return Err("invalid intermediate_size=0".to_string());
        }

        let weights = SatWeights {
            hidden_size: config.hidden_size,
            num_heads: config.num_attention_heads,
            head_dim: config.hidden_size / config.num_attention_heads,
            layer_norm_eps: config.layer_norm_eps,
            pad_token_id: config.pad_token_id,
            bos_token_id: config.bos_token_id,
            eos_token_id: config.eos_token_id,
            effective_lookahead,
            lookahead_layers,
            word_embeddings: WordEmbeddings::Mmap {
                mmap,
                byte_offset: word_emb_offset,
                byte_len: word_emb_len,
                dtype: word_emb_dtype,
                vocab_size,
                hidden_size: config.hidden_size,
            },
            position_embeddings,
            token_type_embedding,
            emb_ln_w,
            emb_ln_b,
            layers,
            classifier_w,
            classifier_b,
        };

        Ok(Self { tokenizer, weights })
    }

    pub(super) fn predict_end_byte_probs(&self, text: &str) -> Result<HashMap<usize, f32>, String> {
        let encoding = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| format!("SaT tokenize failed: {e}"))?;
        let ids = encoding.get_ids();
        let offsets = encoding.get_offsets();
        if ids.is_empty() {
            return Ok(HashMap::new());
        }

        let probs = self.weights.predict_token_probs(ids);
        let mut out = HashMap::<usize, f32>::with_capacity(probs.len());
        for (&(start, end), &prob) in offsets.iter().zip(probs.iter()) {
            if end <= start {
                continue;
            }
            out.entry(end)
                .and_modify(|prev| {
                    if prob > *prev {
                        *prev = prob;
                    }
                })
                .or_insert(prob);
        }
        Ok(out)
    }
}

type SatCacheSlot = Option<(PathBuf, Result<Arc<SatModel>, String>)>;

fn cached_sat_model(model_dir: &Path) -> Option<Arc<SatModel>> {
    static CACHE: OnceLock<Mutex<SatCacheSlot>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(None));
    let key = model_dir.to_path_buf();

    if let Ok(guard) = cache.lock()
        && let Some((cached_path, cached_res)) = guard.as_ref()
        && *cached_path == key
    {
        return cached_res.as_ref().ok().cloned();
    }

    let loaded = SatModel::load(model_dir).map(Arc::new);
    if let Err(ref err) = loaded {
        eprintln!(
            "[oneasr-core::sat] unable to load SaT model from {}: {err}; falling back to rules/BudouX",
            model_dir.display()
        );
    }
    let out = loaded.as_ref().ok().cloned();
    if let Ok(mut guard) = cache.lock() {
        *guard = Some((key, loaded));
    }
    out
}

pub(super) fn load_cached_sat_model(tuning: &TuningConfig) -> Option<Arc<SatModel>> {
    if !tuning.use_sat {
        return None;
    }
    let dir_str = tuning.sat_model_dir.trim();
    if dir_str.is_empty() {
        return None;
    }
    cached_sat_model(Path::new(dir_str))
}

pub(super) fn is_sat_available(tuning: &TuningConfig) -> bool {
    load_cached_sat_model(tuning).is_some()
}

#[derive(Default)]
struct SpanSatResult {
    inter_word_splits: Vec<usize>,
    intra_word_splits: Vec<(usize, Vec<usize>)>,
}

struct SpanInference<'a> {
    span_start: usize,
    span_end: usize,
    span_text: &'a str,
    ranges: &'a [Option<(usize, usize)>],
    end_probs: &'a HashMap<usize, f32>,
}

struct OverlongFallback<'a> {
    span_start: usize,
    span_end: usize,
    max_chars: usize,
    fallback_floor: f32,
    candidate_probs: &'a HashMap<usize, f32>,
    intra_barriers: &'a [usize],
}

pub(super) fn apply_sat_splits(
    words: &mut Vec<WordTokenDto>,
    hard_split_points: &mut Vec<(usize, SplitReason)>,
    semantic_spans: &[(usize, usize)],
    tuning: &TuningConfig,
    soft_max_chars: Option<usize>,
) {
    if !tuning.use_sat {
        return;
    }
    let dir_str = tuning.sat_model_dir.trim();
    if dir_str.is_empty() {
        return;
    }
    let Some(model) = cached_sat_model(Path::new(dir_str)) else {
        return;
    };
    let threshold = tuning.sat_threshold;

    let results: Vec<SpanSatResult> = semantic_spans
        .par_iter()
        .filter_map(|&(span_start, span_end)| {
            if span_end < span_start || span_end >= words.len() {
                return None;
            }
            let span_words = &words[span_start..=span_end];
            let (span_text, ranges) = join_words_with_byte_ranges(span_words);
            if span_text.chars().filter(|c| !c.is_whitespace()).count() < MIN_SPAN_NON_WS_CHARS {
                return None;
            }
            let Ok(end_probs) = model.predict_end_byte_probs(&span_text) else {
                return None;
            };
            let span = SpanInference {
                span_start,
                span_end,
                span_text: &span_text,
                ranges: &ranges,
                end_probs: &end_probs,
            };
            Some(map_end_probs_to_span_result(
                words,
                &span,
                threshold,
                soft_max_chars,
            ))
        })
        .collect();

    apply_span_results_to_words(words, hard_split_points, results);
}

fn join_words_with_byte_ranges(words: &[WordTokenDto]) -> (String, Vec<Option<(usize, usize)>>) {
    let pieces = spacing_pieces(words.iter().map(|w| w.word.as_str()));
    let mut text = String::new();
    let mut ranges = Vec::with_capacity(words.len());
    let mut piece_iter = pieces.into_iter();

    for word in words {
        if word.word.trim().is_empty() {
            ranges.push(None);
            continue;
        }
        if let Some(piece) = piece_iter.next() {
            if piece.space_before {
                text.push(' ');
            }
            let start = text.len();
            text.push_str(&piece.text);
            let end = text.len();
            ranges.push(Some((start, end)));
        } else {
            ranges.push(None);
        }
    }
    (text, ranges)
}

fn inter_word_gap(words: &[WordTokenDto], idx: usize) -> f64 {
    let Some(left) = words.get(idx) else {
        return 0.0;
    };
    let Some(right) = words.get(idx + 1) else {
        return 0.0;
    };
    if left.end.is_finite() && right.start.is_finite() {
        (right.start - left.end).max(0.0)
    } else {
        0.0
    }
}

fn map_end_probs_to_span_result(
    words: &[WordTokenDto],
    span: &SpanInference<'_>,
    threshold: f32,
    soft_max_chars: Option<usize>,
) -> SpanSatResult {
    let span_len = span.span_end - span.span_start + 1;
    let mut candidate_probs = HashMap::<usize, f32>::new();
    let mut inter_word_splits = Vec::new();
    let mut intra_word_splits = Vec::new();
    let mut intra_barriers = Vec::new();

    for (local_i, &range) in span.ranges.iter().enumerate().take(span_len) {
        let Some((w_start, w_end)) = range else {
            continue;
        };
        let global_i = span.span_start + local_i;
        let word = &words[global_i];
        if w_end > w_start
            && word.word.len() == w_end - w_start
            && &span.span_text[w_start..w_end] == word.word.as_str()
        {
            let prev_gap = global_i
                .checked_sub(1)
                .map(|p| inter_word_gap(words, p))
                .unwrap_or(0.0);
            let next_gap = inter_word_gap(words, global_i);
            let intra_threshold = if prev_gap.max(next_gap) >= PAUSE_JOINT_GAP_SEC {
                (threshold * INTRA_PAUSE_SCALE).max(INTRA_PAUSE_FLOOR)
            } else {
                threshold
            };
            let next_word = words
                .get(global_i + 1)
                .map(|w| w.word.as_str())
                .unwrap_or("");
            let mut cuts = Vec::new();
            let mut last_cut = 0usize;
            for byte_pos in (w_start + 1)..w_end {
                let Some(&prob) = span.end_probs.get(&byte_pos) else {
                    continue;
                };
                if prob < intra_threshold {
                    continue;
                }
                let rel = byte_pos - w_start;
                if rel <= last_cut || !word.word.is_char_boundary(rel) {
                    continue;
                }
                let left_part = &word.word[last_cut..rel];
                let right_part = &word.word[rel..];
                if is_valid_intra_token_split(left_part, right_part, next_word) {
                    cuts.push(rel);
                    last_cut = rel;
                }
            }
            if !cuts.is_empty() {
                intra_word_splits.push((global_i, cuts));
                intra_barriers.push(global_i);
            }
        }
    }

    for local_i in 0..span_len.saturating_sub(1) {
        let Some((_, left_end)) = span.ranges[local_i] else {
            continue;
        };
        let next_start = span.ranges[local_i + 1..]
            .iter()
            .find_map(|r| r.map(|(s, _)| s))
            .unwrap_or(left_end);

        let mut max_prob = 0.0f32;
        for byte_pos in left_end..=next_start {
            if let Some(&p) = span.end_probs.get(&byte_pos)
                && p > max_prob
            {
                max_prob = p;
            }
        }
        if max_prob <= 0.0 {
            continue;
        }

        let candidate = span.span_start + local_i;
        if let Some(resolved) = resolve_guarded_split(words, candidate, span.span_end) {
            candidate_probs
                .entry(resolved)
                .and_modify(|prev| {
                    if max_prob > *prev {
                        *prev = max_prob;
                    }
                })
                .or_insert(max_prob);
            let gap = inter_word_gap(words, resolved);
            let eff_threshold = if gap >= PAUSE_JOINT_GAP_SEC {
                (threshold * PAUSE_JOINT_SCALE).max(PAUSE_JOINT_FLOOR)
            } else {
                threshold
            };
            if max_prob >= eff_threshold && inter_word_splits.last().copied() != Some(resolved) {
                inter_word_splits.push(resolved);
            }
        }
    }

    if let Some(max_chars) = soft_max_chars
        && max_chars > 0
    {
        let fallback_floor = (threshold * 0.35).max(0.05);
        let cfg = OverlongFallback {
            span_start: span.span_start,
            span_end: span.span_end,
            max_chars,
            fallback_floor,
            candidate_probs: &candidate_probs,
            intra_barriers: &intra_barriers,
        };
        add_overlong_peak_splits(words, &cfg, &mut inter_word_splits);
    }

    inter_word_splits.sort_unstable();
    inter_word_splits.dedup();
    SpanSatResult {
        inter_word_splits,
        intra_word_splits,
    }
}

fn apply_span_results_to_words(
    words: &mut Vec<WordTokenDto>,
    hard_split_points: &mut Vec<(usize, SplitReason)>,
    results: Vec<SpanSatResult>,
) {
    let mut inter_splits = Vec::new();
    let mut intra_map: HashMap<usize, Vec<usize>> = HashMap::new();
    for res in results {
        inter_splits.extend(res.inter_word_splits);
        for (word_idx, cuts) in res.intra_word_splits {
            intra_map.entry(word_idx).or_default().extend(cuts);
        }
    }

    if inter_splits.is_empty() && intra_map.is_empty() {
        return;
    }

    if intra_map.is_empty() {
        inter_splits.sort_unstable();
        inter_splits.dedup();
        hard_split_points.extend(
            inter_splits
                .into_iter()
                .map(|idx| (idx, SplitReason::TerminalPunctuation)),
        );
        hard_split_points.sort_by_key(|(index, _)| *index);
        hard_split_points.dedup_by_key(|(index, _)| *index);
        return;
    }

    for cuts in intra_map.values_mut() {
        cuts.sort_unstable();
        cuts.dedup();
    }

    let orig_len = words.len();
    let mut new_words = Vec::with_capacity(orig_len + intra_map.len());
    let mut orig_end_to_new_end = vec![0usize; orig_len];
    let mut new_intra_splits = Vec::new();

    for (orig_idx, word) in words.iter().enumerate() {
        if let Some(cuts) = intra_map.get(&orig_idx) {
            let pieces = split_word_token(word, cuts);
            let piece_count = pieces.len();
            for (p_idx, piece) in pieces.into_iter().enumerate() {
                let new_idx = new_words.len();
                new_words.push(piece);
                if p_idx + 1 < piece_count {
                    new_intra_splits.push((new_idx, SplitReason::TerminalPunctuation));
                }
            }
            orig_end_to_new_end[orig_idx] = new_words.len() - 1;
        } else {
            let new_idx = new_words.len();
            new_words.push(word.clone());
            orig_end_to_new_end[orig_idx] = new_idx;
        }
    }

    let mut remapped_hard: Vec<(usize, SplitReason)> = hard_split_points
        .iter()
        .filter_map(|&(idx, reason)| orig_end_to_new_end.get(idx).map(|&mapped| (mapped, reason)))
        .collect();
    remapped_hard.extend(new_intra_splits);
    remapped_hard.extend(inter_splits.into_iter().filter_map(|idx| {
        orig_end_to_new_end
            .get(idx)
            .map(|&mapped| (mapped, SplitReason::TerminalPunctuation))
    }));
    remapped_hard.sort_by_key(|(index, _)| *index);
    remapped_hard.dedup_by_key(|(index, _)| *index);

    *words = new_words;
    *hard_split_points = remapped_hard;
}

fn split_word_token(word: &WordTokenDto, byte_cuts: &[usize]) -> Vec<WordTokenDto> {
    let mut parts: Vec<&str> = Vec::with_capacity(byte_cuts.len() + 1);
    let mut prev = 0usize;
    for &cut in byte_cuts {
        if cut > prev && cut < word.word.len() && word.word.is_char_boundary(cut) {
            parts.push(&word.word[prev..cut]);
            prev = cut;
        }
    }
    if prev < word.word.len() {
        parts.push(&word.word[prev..]);
    }
    if parts.len() <= 1 {
        return vec![word.clone()];
    }

    let char_counts: Vec<usize> = parts.iter().map(|p| p.chars().count().max(1)).collect();
    let total_chars: usize = char_counts.iter().sum();
    let valid_time = word.start.is_finite() && word.end.is_finite() && word.end > word.start;
    let duration = if valid_time {
        word.end - word.start
    } else {
        0.0
    };

    let mut out = Vec::with_capacity(parts.len());
    let mut chars_so_far = 0usize;
    for (idx, (&part, &chars)) in parts.iter().zip(char_counts.iter()).enumerate() {
        let (start, end) = if valid_time {
            let s = word.start + duration * (chars_so_far as f64 / total_chars as f64);
            let e = if idx + 1 == parts.len() {
                word.end
            } else {
                word.start + duration * ((chars_so_far + chars) as f64 / total_chars as f64)
            };
            (s, e)
        } else {
            (word.start, word.end)
        };
        chars_so_far += chars;
        out.push(WordTokenDto {
            start,
            end,
            word: part.to_string(),
        });
    }
    out
}

fn is_valid_intra_token_split(left_part: &str, right_part: &str, next_word: &str) -> bool {
    if left_part.trim().is_empty() || right_part.trim().is_empty() {
        return false;
    }
    if ends_with_opening_punct(left_part) || starts_with_closing_punct(right_part) {
        return false;
    }
    if is_numeric_continuation(left_part, right_part) {
        return false;
    }
    if starts_with_ja_orthographic_tail(right_part) {
        return false;
    }
    if is_ja_honorific_prefix_bind(left_part, right_part)
        || is_ja_name_suffix_bind(left_part, right_part)
        || is_split_hai(left_part, right_part)
    {
        return false;
    }
    if is_line_start_bound_particle(right_part) && !is_split_ja_starter(right_part, next_word) {
        return false;
    }
    if is_same_script_compound(left_part, right_part) {
        return false;
    }
    true
}

fn is_same_script_compound(left_part: &str, right_part: &str) -> bool {
    let Some(l_ch) = left_part.chars().next_back() else {
        return false;
    };
    let Some(r_ch) = right_part.chars().next() else {
        return false;
    };
    if l_ch.is_ascii_alphanumeric() && r_ch.is_ascii_alphanumeric() {
        return true;
    }
    if is_cjk_ideograph(l_ch) && is_cjk_ideograph(r_ch) {
        return true;
    }
    if is_katakana_char(l_ch) && is_katakana_char(r_ch) {
        return true;
    }
    false
}

fn is_cjk_ideograph(c: char) -> bool {
    matches!(
        c as u32,
        0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x3005
    )
}

fn is_katakana_char(c: char) -> bool {
    matches!(c as u32, 0x30A0..=0x30FF | 0xFF66..=0xFF9F)
}

fn count_non_ws_chars(words: &[WordTokenDto], start: usize, end: usize) -> usize {
    words[start..=end]
        .iter()
        .map(|w| w.word.chars().filter(|c| !c.is_whitespace()).count())
        .sum()
}

fn add_overlong_peak_splits(
    words: &[WordTokenDto],
    cfg: &OverlongFallback<'_>,
    splits: &mut Vec<usize>,
) {
    const MIN_SIDE_CHARS: usize = 4;

    let mut barriers = splits.clone();
    barriers.extend_from_slice(cfg.intra_barriers);
    barriers.sort_unstable();
    barriers.dedup();

    let mut queue = Vec::new();
    let mut cursor = cfg.span_start;
    for cut in barriers {
        if cut >= cursor && cut < cfg.span_end {
            queue.push((cursor, cut));
            cursor = cut + 1;
        }
    }
    if cursor <= cfg.span_end {
        queue.push((cursor, cfg.span_end));
    }

    while let Some((sub_start, sub_end)) = queue.pop() {
        if sub_end <= sub_start || count_non_ws_chars(words, sub_start, sub_end) <= cfg.max_chars {
            continue;
        }
        let mut best: Option<(usize, f32)> = None;
        for (&idx, &prob) in cfg.candidate_probs {
            if idx < sub_start || idx >= sub_end || prob < cfg.fallback_floor {
                continue;
            }
            if count_non_ws_chars(words, sub_start, idx) < MIN_SIDE_CHARS
                || count_non_ws_chars(words, idx + 1, sub_end) < MIN_SIDE_CHARS
            {
                continue;
            }
            if best.is_none_or(|(_, best_p)| prob > best_p) {
                best = Some((idx, prob));
            }
        }
        if let Some((best_idx, _)) = best {
            splits.push(best_idx);
            queue.push((sub_start, best_idx));
            queue.push((best_idx + 1, sub_end));
        }
    }
}

fn resolve_guarded_split(
    words: &[WordTokenDto],
    candidate: usize,
    span_end: usize,
) -> Option<usize> {
    let mut idx = candidate;
    for _ in 0..=2 {
        if idx >= span_end {
            return None;
        }
        let left = words[idx].word.as_str();
        let right = words[idx + 1].word.as_str();
        let next2 = words.get(idx + 2).map(|w| w.word.as_str()).unwrap_or("");

        if ends_with_opening_punct(left) || starts_with_closing_punct(right) {
            return None;
        }
        if is_numeric_continuation(left, right) {
            return None;
        }

        let split_starter = is_split_ja_starter(right, next2);
        if !split_starter && is_shiftable_final_particle(right) {
            idx += 1;
            continue;
        }

        if !split_starter && is_line_start_bound_particle(right) {
            return None;
        }

        if is_ja_honorific_prefix_bind(left, right)
            || is_ja_name_suffix_bind(left, right)
            || is_split_hai(left, right)
            || starts_with_ja_orthographic_tail(right)
        {
            return None;
        }
        return Some(idx);
    }
    None
}

fn starts_with_ja_orthographic_tail(token: &str) -> bool {
    const JA_ORTHO_TAILS: &str = "ーｰぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮ";
    let r = strip_token(token);
    r.chars().next().is_some_and(|c| JA_ORTHO_TAILS.contains(c))
}

fn is_shiftable_final_particle(token: &str) -> bool {
    let raw = token.trim();
    if SHIFT_FINAL_PARTICLES.contains(&raw) {
        return true;
    }
    let stripped = strip_token(raw);
    !stripped.is_empty() && SHIFT_FINAL_PARTICLES.contains(&stripped)
}

fn ends_with_opening_punct(token: &str) -> bool {
    token
        .trim()
        .chars()
        .next_back()
        .is_some_and(is_opening_punctuation)
}

fn starts_with_closing_punct(token: &str) -> bool {
    token
        .trim()
        .chars()
        .next()
        .is_some_and(is_closing_punctuation)
}

fn roberta_position_ids(ids: &[u32], pad_token_id: u32, max_pos: usize) -> Vec<usize> {
    let cap = max_pos.saturating_sub(1);
    let mut cumsum = 0usize;
    ids.iter()
        .map(|&id| {
            let is_non_pad = usize::from(id != pad_token_id);
            cumsum += is_non_pad;
            (cumsum * is_non_pad + pad_token_id as usize).min(cap)
        })
        .collect()
}

fn compute_windows(total: usize, max_window: usize, stride: usize) -> Vec<(usize, usize)> {
    if total == 0 {
        return Vec::new();
    }
    let block = max_window.clamp(1, total);
    let step = stride.max(1);
    let mut out = Vec::new();
    let mut start = 0usize;
    loop {
        let end = (start + block).min(total);
        out.push((start, end));
        if end >= total {
            break;
        }
        start += step;
    }
    out
}

fn add_bias_in_place(mat: &mut Array2<f32>, bias: &Array1<f32>) {
    for mut row in mat.rows_mut() {
        for (v, &b) in row.iter_mut().zip(bias.iter()) {
            *v += b;
        }
    }
}

fn layer_norm_in_place(mat: &mut Array2<f32>, weight: &Array1<f32>, bias: &Array1<f32>, eps: f32) {
    let hidden = mat.ncols() as f64;
    if hidden == 0.0 {
        return;
    }
    for mut row in mat.rows_mut() {
        let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / hidden;
        let var = row
            .iter()
            .map(|&v| {
                let d = f64::from(v) - mean;
                d * d
            })
            .sum::<f64>()
            / hidden;
        let inv_std = (1.0 / (var + f64::from(eps)).sqrt()) as f32;
        let mean_f32 = mean as f32;
        for ((v, &w), &b) in row.iter_mut().zip(weight.iter()).zip(bias.iter()) {
            *v = (*v - mean_f32) * inv_std * w + b;
        }
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + erff_approx(x * FRAC_1_SQRT_2))
}

#[inline]
fn erff_approx(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0f64 } else { 1.0f64 };
    let ax = f64::from(x.abs());
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let y = 1.0 - poly * (-ax * ax).exp();
    (sign * y) as f32
}

fn decode_slice(raw: &[u8], dtype: Dtype, dst: &mut [f32]) {
    match dtype {
        Dtype::F32 => {
            for (chunk, out) in raw.as_chunks::<4>().0.iter().zip(dst.iter_mut()) {
                *out = f32::from_le_bytes(*chunk);
            }
        }
        Dtype::F16 => {
            for (chunk, out) in raw.as_chunks::<2>().0.iter().zip(dst.iter_mut()) {
                *out = f16::from_le_bytes(*chunk).to_f32();
            }
        }
        Dtype::BF16 => {
            for (chunk, out) in raw.as_chunks::<2>().0.iter().zip(dst.iter_mut()) {
                *out = bf16::from_le_bytes(*chunk).to_f32();
            }
        }
        _ => dst.fill(0.0),
    }
}

fn tensor_to_vec(view: &TensorView<'_>, name: &str) -> Result<Vec<f32>, String> {
    let dtype = view.dtype();
    let count: usize = view.shape().iter().product();
    let mut out = vec![0.0f32; count];
    match dtype {
        Dtype::F32 | Dtype::F16 | Dtype::BF16 => {
            decode_slice(view.data(), dtype, &mut out);
            Ok(out)
        }
        other => Err(format!("unsupported dtype {other:?} for tensor {name}")),
    }
}

fn load_1d(st: &SafeTensors<'_>, name: &str) -> Result<Array1<f32>, String> {
    let view = st
        .tensor(name)
        .map_err(|e| format!("missing tensor {name}: {e}"))?;
    if view.shape().len() != 1 {
        return Err(format!("expected 1D tensor {name}, got {:?}", view.shape()));
    }
    let data = tensor_to_vec(&view, name)?;
    Ok(Array1::from_vec(data))
}

fn load_2d(st: &SafeTensors<'_>, name: &str) -> Result<Array2<f32>, String> {
    let view = st
        .tensor(name)
        .map_err(|e| format!("missing tensor {name}: {e}"))?;
    let shape = view.shape();
    if shape.len() != 2 {
        return Err(format!("expected 2D tensor {name}, got {shape:?}"));
    }
    let data = tensor_to_vec(&view, name)?;
    Array2::from_shape_vec((shape[0], shape[1]), data)
        .map_err(|e| format!("reshape {name} failed: {e}"))
}

fn load_2d_transposed(st: &SafeTensors<'_>, name: &str) -> Result<Array2<f32>, String> {
    let view = st
        .tensor(name)
        .map_err(|e| format!("missing tensor {name}: {e}"))?;
    let shape = view.shape();
    if shape.len() != 2 {
        return Err(format!("expected 2D tensor {name}, got {shape:?}"));
    }
    let (rows, cols) = (shape[0], shape[1]);
    let data = tensor_to_vec(&view, name)?;
    let mut transposed = vec![0.0f32; rows * cols];
    for (r, src_row) in data.chunks_exact(cols).enumerate() {
        for (c, &val) in src_row.iter().enumerate() {
            transposed[c * rows + r] = val;
        }
    }
    Array2::from_shape_vec((cols, rows), transposed)
        .map_err(|e| format!("transpose {name} failed: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sentence_boundary::util::join_words;

    #[test]
    fn erff_and_gelu_match_reference() {
        assert!(erff_approx(0.0).abs() < 1e-6);
        assert!((erff_approx(1.0) - 0.842_700_8).abs() < 1e-5);
        assert!((erff_approx(-1.0) + 0.842_700_8).abs() < 1e-5);
        assert!((erff_approx(2.0) - 0.995_322_3).abs() < 1e-5);

        assert!(gelu(0.0).abs() < 1e-6);
        assert!((gelu(1.0) - 0.841_344_7).abs() < 1e-5);
        assert!((gelu(-1.0) + 0.158_655_3).abs() < 1e-5);
    }

    #[test]
    fn roberta_position_ids_follow_padding_convention() {
        let ids = [0u32, 42, 99, 2];
        assert_eq!(roberta_position_ids(&ids, 1, 514), vec![2, 3, 4, 5]);
        let padded = [0u32, 42, 1, 1];
        assert_eq!(roberta_position_ids(&padded, 1, 514), vec![2, 3, 1, 1]);
    }

    #[test]
    fn sliding_window_covers_long_sequences() {
        assert_eq!(compute_windows(10, 510, 256), vec![(0, 10)]);
        assert_eq!(compute_windows(700, 510, 256), vec![(0, 510), (256, 700)]);
        assert_eq!(
            compute_windows(1000, 510, 256),
            vec![(0, 510), (256, 766), (512, 1000)]
        );
    }

    #[test]
    fn tiny_sat_forward_pass_produces_valid_probabilities() {
        let hidden = 4;
        let inter = 8;
        let weights = SatWeights {
            hidden_size: hidden,
            num_heads: 2,
            head_dim: 2,
            layer_norm_eps: 1e-5,
            pad_token_id: 1,
            bos_token_id: 0,
            eos_token_id: 2,
            effective_lookahead: None,
            lookahead_layers: 1,
            word_embeddings: WordEmbeddings::Owned(
                Array2::from_shape_vec(
                    (5, hidden),
                    vec![
                        0.1, -0.2, 0.3, -0.4, // 0: bos
                        0.0, 0.0, 0.0, 0.0, // 1: pad
                        -0.1, 0.2, -0.3, 0.4, // 2: eos
                        1.0, 0.0, -1.0, 0.5, // 3: token a
                        -0.5, 1.0, 0.5, -1.0, // 4: token b
                    ],
                )
                .unwrap(),
            ),
            position_embeddings: Array2::zeros((16, hidden)),
            token_type_embedding: Array1::zeros(hidden),
            emb_ln_w: Array1::ones(hidden),
            emb_ln_b: Array1::zeros(hidden),
            layers: vec![EncoderLayer {
                q_w_t: Array2::eye(hidden),
                q_b: Array1::zeros(hidden),
                k_w_t: Array2::eye(hidden),
                k_b: Array1::zeros(hidden),
                v_w_t: Array2::eye(hidden),
                v_b: Array1::zeros(hidden),
                attn_out_w_t: Array2::eye(hidden),
                attn_out_b: Array1::zeros(hidden),
                attn_ln_w: Array1::ones(hidden),
                attn_ln_b: Array1::zeros(hidden),
                ffn_inter_w_t: Array2::zeros((hidden, inter)),
                ffn_inter_b: Array1::zeros(inter),
                ffn_out_w_t: Array2::zeros((inter, hidden)),
                ffn_out_b: Array1::zeros(hidden),
                out_ln_w: Array1::ones(hidden),
                out_ln_b: Array1::zeros(hidden),
            }],
            classifier_w: Array1::from_vec(vec![1.0, -1.0, 0.5, 0.0]),
            classifier_b: 0.25,
        };

        let probs = weights.predict_token_probs(&[3, 4]);
        assert_eq!(probs.len(), 2);
        for p in probs {
            assert!(p.is_finite() && (0.0..=1.0).contains(&p));
        }
    }

    #[test]
    fn join_words_with_byte_ranges_matches_join_words() {
        let words: Vec<WordTokenDto> = ["困った", "な", "ちゃんと", "定職"]
            .into_iter()
            .map(WordTokenDto::untimed)
            .collect();
        let (text, ranges) = join_words_with_byte_ranges(&words);
        assert_eq!(text, join_words(words.iter().map(|w| w.word.as_str())));
        assert_eq!(ranges.len(), words.len());
        for (w, r) in words.iter().zip(ranges.iter()) {
            let (s, e) = r.unwrap();
            assert_eq!(&text[s..e], w.word);
        }
    }

    #[test]
    fn map_sat_probs_shifts_glottal_and_guards_bound_particles() {
        let words: Vec<WordTokenDto> = [
            "困った",
            "な",
            "ちゃんと",
            "仕事",
            "を",
            "する",
            "から",
            "な",
            "っ",
            "まったく",
        ]
        .into_iter()
        .map(WordTokenDto::untimed)
        .collect();
        let (text, ranges) = join_words_with_byte_ranges(&words);
        let mut probs = HashMap::new();
        // Fire right after "困ったな" (index 1)
        probs.insert(ranges[1].unwrap().1, 0.90);
        // Misfire between "仕事" (index 3) and "を" (index 4): must be rejected!
        probs.insert(ranges[3].unwrap().1, 0.90);
        // Fire after "な" (index 7), right before "っ" (index 8): must shift to after "っ" (index 8)!
        probs.insert(ranges[7].unwrap().1, 0.85);

        let span = SpanInference {
            span_start: 0,
            span_end: words.len() - 1,
            span_text: &text,
            ranges: &ranges,
            end_probs: &probs,
        };
        let res = map_end_probs_to_span_result(&words, &span, 0.25, Some(22));
        assert_eq!(res.inter_word_splits, vec![1, 8]);
        assert!(res.intra_word_splits.is_empty());
    }

    #[test]
    fn overlong_span_splits_at_sat_subthreshold_peaks() {
        let words: Vec<WordTokenDto> = [
            "ちょっと",
            "待ってろ",
            "はい",
            "もしもし",
            "ああ",
            "どうも",
            "関根",
            "部長",
            "はい",
            "おはようございます",
        ]
        .into_iter()
        .map(WordTokenDto::untimed)
        .collect();
        let (text, ranges) = join_words_with_byte_ranges(&words);
        let mut probs = HashMap::new();
        // Sub-threshold semantic peaks (0.18 / 0.21 < 0.25) on a 33-char run-on span:
        probs.insert(ranges[1].unwrap().1, 0.18);
        probs.insert(ranges[7].unwrap().1, 0.21);

        let span = SpanInference {
            span_start: 0,
            span_end: words.len() - 1,
            span_text: &text,
            ranges: &ranges,
            end_probs: &probs,
        };
        let res = map_end_probs_to_span_result(&words, &span, 0.25, Some(22));
        assert_eq!(res.inter_word_splits, vec![1, 7]);
    }

    #[test]
    fn sat_allows_split_japanese_starters_without_shifting() {
        let words: Vec<WordTokenDto> = [
            "かけて",
            "くる",
            "で",
            "も",
            "大丈夫",
            "よ",
            "な",
            "ので",
            "行く",
            "ね",
            "だ",
            "って",
            "無理",
        ]
        .into_iter()
        .map(WordTokenDto::untimed)
        .collect();
        let (text, ranges) = join_words_with_byte_ranges(&words);
        let mut probs = HashMap::new();
        // Split before で+も (1), before な+ので (5), and before だ+って (9)
        probs.insert(ranges[1].unwrap().1, 0.85);
        probs.insert(ranges[5].unwrap().1, 0.85);
        probs.insert(ranges[9].unwrap().1, 0.85);

        let span = SpanInference {
            span_start: 0,
            span_end: words.len() - 1,
            span_text: &text,
            ranges: &ranges,
            end_probs: &probs,
        };
        let res = map_end_probs_to_span_result(&words, &span, 0.25, Some(22));
        assert_eq!(res.inter_word_splits, vec![1, 5, 9]);
    }

    #[test]
    fn sat_splits_fused_hiragana_tokens_and_protects_compounds() {
        let mut words = vec![
            WordTokenDto {
                start: 10.0,
                end: 11.0,
                word: "持ってきてない".to_string(),
            },
            WordTokenDto {
                start: 12.8,
                end: 13.7,
                word: "しもう".to_string(),
            },
            WordTokenDto {
                start: 15.8,
                end: 16.5,
                word: "部長".to_string(),
            },
            WordTokenDto {
                start: 16.5,
                end: 17.2,
                word: "サンドイッチ".to_string(),
            },
            WordTokenDto {
                start: 18.5,
                end: 19.1,
                word: "ねう".to_string(),
            },
            WordTokenDto {
                start: 19.1,
                end: 19.4,
                word: "ん".to_string(),
            },
        ];
        let (text, ranges) = join_words_with_byte_ranges(&words);
        let mut probs = HashMap::new();
        // Fire inside "しもう" after "し" (3 bytes) with sub-threshold 0.18 boosted by 1.8s pause
        probs.insert(ranges[1].unwrap().0 + "し".len(), 0.18);
        // Misfire inside Kanji compound "部長" and Katakana compound "サンドイッチ": must be blocked!
        probs.insert(ranges[2].unwrap().0 + "部".len(), 0.95);
        probs.insert(ranges[3].unwrap().0 + "サンド".len(), 0.95);
        // Fire inside "ねう" after "ね" (3 bytes)
        probs.insert(ranges[4].unwrap().0 + "ね".len(), 0.80);

        let span = SpanInference {
            span_start: 0,
            span_end: words.len() - 1,
            span_text: &text,
            ranges: &ranges,
            end_probs: &probs,
        };
        let res = map_end_probs_to_span_result(&words, &span, 0.25, Some(22));
        assert_eq!(res.intra_word_splits, vec![(1, vec![3]), (4, vec![3])]);

        let mut hard_splits = vec![(1, SplitReason::VadGap)];
        apply_span_results_to_words(&mut words, &mut hard_splits, vec![res]);

        let joined = words
            .iter()
            .map(|w| w.word.as_str())
            .collect::<Vec<_>>()
            .join("|");
        let expected = "持ってきてない|し|もう|部長|サンドイッチ|ね|う|ん";
        assert_eq!(joined, expected);
        // "しもう" (12.8..13.7, 3 chars) -> "し" (12.8..13.1), "もう" (13.1..13.7)
        assert!((words[1].start - 12.8).abs() < 1e-6);
        assert!((words[1].end - 13.1).abs() < 1e-6);
        assert!((words[2].start - 13.1).abs() < 1e-6);
        assert!((words[2].end - 13.7).abs() < 1e-6);
        // Intra split after "し" (1), remapped VadGap after "もう" (2), intra split after "ね" (5)
        let split_indices: Vec<usize> = hard_splits.iter().map(|(idx, _)| *idx).collect();
        assert_eq!(split_indices, vec![1, 2, 5]);
    }

    #[test]
    fn pause_aware_threshold_boosts_weak_sat_signal_across_long_pause() {
        let words = vec![
            WordTokenDto {
                start: 0.0,
                end: 1.0,
                word: "義和君".to_string(),
            },
            WordTokenDto {
                start: 2.3,
                end: 3.1,
                word: "おばさん".to_string(),
            },
            WordTokenDto {
                start: 3.15,
                end: 3.8,
                word: "来たよ".to_string(),
            },
        ];
        let (text, ranges) = join_words_with_byte_ranges(&words);
        let mut probs = HashMap::new();
        // Both boundaries have weak 0.10 prob; only index 0 (1.3s gap) passes pause-joint gate.
        probs.insert(ranges[0].unwrap().1, 0.10);
        probs.insert(ranges[1].unwrap().1, 0.10);

        let span = SpanInference {
            span_start: 0,
            span_end: words.len() - 1,
            span_text: &text,
            ranges: &ranges,
            end_probs: &probs,
        };
        let res = map_end_probs_to_span_result(&words, &span, 0.25, Some(22));
        assert_eq!(res.inter_word_splits, vec![0]);
    }

    #[test]
    fn sat_pure_profile_skips_ja_spoken_rules_for_nanika_and_nandaka() {
        use crate::sentence_boundary::profile::profile_for_lang_with;
        use crate::sentence_boundary::semantic::build_split_points_from_hard_boundaries;

        let words: Vec<WordTokenDto> = ["先っぽ", "から", "何", "か", "出てきた", "わよ"]
            .into_iter()
            .map(WordTokenDto::untimed)
            .collect();

        let rule_profile = profile_for_lang_with("ja", true, false, false);
        assert!(
            !build_split_points_from_hard_boundaries(&words[..], &*rule_profile).is_empty(),
            "legacy rules split on bare か"
        );

        let pure_profile = profile_for_lang_with("ja", true, true, false);
        assert!(
            build_split_points_from_hard_boundaries(&words[..], &*pure_profile).is_empty(),
            "SaT pure mode must not split 先っぽから何か / 出てきたわよ"
        );
        assert_eq!(pure_profile.force_unit_ceiling(22.0), 25.0);
    }

    #[test]
    fn empty_sat_dir_is_a_clean_noop() {
        let mut words: Vec<WordTokenDto> = ["困った", "な", "ちゃんと", "働く"]
            .into_iter()
            .map(WordTokenDto::untimed)
            .collect();
        let mut splits = Vec::new();
        let tuning = TuningConfig::default();
        let span = [(0, words.len() - 1)];
        apply_sat_splits(&mut words, &mut splits, &span, &tuning, Some(22));
        assert!(splits.is_empty());
        assert_eq!(words.len(), 4);
    }
}
