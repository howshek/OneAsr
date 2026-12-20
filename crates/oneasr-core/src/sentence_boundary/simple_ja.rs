use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::path::Path;
use std::sync::Mutex;

use rayon::prelude::*;

use crate::diagnostics::trace_log;
use crate::settings::TuningConfig;
use crate::subtitle::text_rules::has_break_terminal_punctuation;

use super::WordTokenDto;
use super::assembly::{
    build_boundaries_from_split_points, build_micro_chunks, build_sentences_from_word_spans,
};
use super::boundary_rules::{
    is_closing_punctuation, is_ja_name_suffix_bind, is_ja_pure_filler,
    is_line_start_bound_particle, is_opening_punctuation, is_split_ja_starter, strip_token,
};
use super::budoux;
use super::preset::{SubtitleLengthPreset, subtitle_length_preset_from_id};
use super::sat;
use super::types::{SentenceBoundaryRequest, SourceSentenceStep2, SplitReason};
use super::vad_align;

const MIN_SAT_NON_WS_CHARS: usize = 6;
const STRONG_PAUSE_SEC: f64 = 0.9;
const MEDIUM_PAUSE_SEC: f64 = 0.45;
const STARTER_PAUSE_SEC: f64 = 2.0;
const ORPHAN_GAP_SEC: f64 = 2.5;
const MIN_FOLD_SIDE_CHARS: usize = 3;
const SAFE_CHUNK_PUNCT_MIN_CHARS: usize = 32;
const SAFE_CHUNK_PUNCT_PAUSE_SEC: f64 = 1.0;
const SAFE_CHUNK_UNPUNCT_MAX_CHARS: usize = 120;
const INTRA_CUE_DRIFT_GAP_SEC: f64 = 2.5;
const INTRA_CUE_SHORT_ISLAND_GAP_SEC: f64 = 1.8;
const INTRA_CUE_SHORT_ISLAND_MAX_CHARS: usize = 3;

static LAST_SPLIT_LOG: Mutex<Option<String>> = Mutex::new(None);

pub(crate) fn take_last_split_log() -> Option<String> {
    LAST_SPLIT_LOG.lock().ok().and_then(|mut slot| slot.take())
}

#[derive(Debug, Clone)]
struct CharTiming {
    ch: char,
    start: f64,
    end: f64,
    gap_after: f64,
    orig_word_idx: usize,
}

#[derive(Debug, Clone, Copy)]
enum CutReason {
    Pause { gap: f64 },
    Punct { ch: char },
    Sat { prob: f32, threshold: f32, gap: f64 },
    StarterPause { gap: f64 },
    Budoux { score: f64, gap: f64, sat_prob: f32 },
    HardFallback,
}

impl CutReason {
    fn tag(&self) -> String {
        match *self {
            Self::Pause { gap } => format!("Pause({gap:.2}s)"),
            Self::Punct { ch } => format!("Punct('{ch}')"),
            Self::Sat {
                prob,
                threshold,
                gap,
            } => format!("SaT(p={prob:.2}, thr={threshold:.2}, gap={gap:.2}s)"),
            Self::StarterPause { gap } => format!("StarterPause({gap:.2}s)"),
            Self::Budoux {
                score,
                gap,
                sat_prob,
            } => format!("BudouX(score={score:.2}, gap={gap:.2}s, sat={sat_prob:.2})"),
            Self::HardFallback => "HardFallback".to_string(),
        }
    }
}

#[derive(Debug, Clone)]
struct CueSegment {
    start: usize,
    end: usize,
    cut_after: Option<CutReason>,
}

#[derive(Default)]
struct DriftReport {
    clamped: usize,
    snapped: usize,
    compacted: usize,
    logs: Vec<String>,
}

pub(super) fn build_simple_neural_ja_sentences(
    request: SentenceBoundaryRequest,
    mut words: Vec<WordTokenDto>,
    tuning: &TuningConfig,
) -> Result<SourceSentenceStep2, String> {
    if words.is_empty() {
        return Err("words is empty".to_string());
    }

    let mut drift_report = repair_alignment_drift(&mut words, &request.vad_speech_segments);

    let mut chars = build_char_timings(&words);
    if chars.is_empty() {
        return Err("words is empty".to_string());
    }

    let budoux_cuts = compute_global_budoux_cuts(&chars);
    let pause_split_sec = if request.vad_refine {
        tuning.vad_refine_gap_split_sec
    } else {
        f64::INFINITY
    };
    let safe_chunks = split_safe_chunks(
        &chars,
        &budoux_cuts,
        pause_split_sec,
        tuning.sat_ignore_asr_punct,
    );
    let preset = subtitle_length_preset_from_id(&request.subtitle_length_preset);
    let max_chars = max_chars_for_preset(preset);
    let sat_model = sat::load_cached_sat_model(tuning);

    let mut segments: Vec<CueSegment> = safe_chunks
        .par_iter()
        .flat_map(|&(c_start, c_end, tail_reason)| {
            let mut segs = segment_safe_chunk(
                &chars[c_start..c_end],
                c_start,
                &budoux_cuts,
                pause_split_sec,
                sat_model.as_deref(),
                tuning,
                max_chars,
            );
            if let Some(reason) = tail_reason
                && let Some(last) = segs.last_mut()
            {
                last.cut_after = Some(reason);
            }
            segs
        })
        .collect();

    if let Some(last) = segments.last_mut() {
        last.cut_after = None;
    }

    compact_intra_cue_drift(&mut chars, &segments, &mut drift_report);

    let cue_ranges: Vec<(usize, usize)> = segments.iter().map(|s| (s.start, s.end)).collect();
    let (out_words, spans) = rebuild_words_and_spans(&chars, &cue_ranges);
    if out_words.is_empty() || spans.is_empty() {
        return Err("failed to build sentence spans".to_string());
    }

    let vad_index = vad_align::SpeechSegmentIndex::new(request.vad_speech_segments);
    let micro_chunks = build_micro_chunks(&out_words, &vad_index);
    if micro_chunks.is_empty() {
        return Err("failed to build micro chunks".to_string());
    }

    let split_points: Vec<(usize, SplitReason)> = spans
        .iter()
        .take(spans.len().saturating_sub(1))
        .map(|&(_, end)| (end, SplitReason::TerminalPunctuation))
        .collect();

    let translation_sentences = build_sentences_from_word_spans(&out_words, &spans);
    let boundaries = build_boundaries_from_split_points(&micro_chunks, &split_points);

    if tuning.write_split_log {
        emit_split_log(
            &request.media_path,
            &chars,
            &segments,
            &drift_report,
            translation_sentences.len(),
        );
    }

    Ok(SourceSentenceStep2 {
        task_id: request.task_id,
        media_path: request.media_path,
        source_lang: request.source_lang,
        micro_chunk_total: micro_chunks.len(),
        boundary_total: boundaries.len(),
        sentence_total: translation_sentences.len(),
        micro_chunks,
        boundaries,
        translation_sentences,
        words: out_words,
    })
}

fn max_chars_for_preset(preset: SubtitleLengthPreset) -> usize {
    match preset {
        SubtitleLengthPreset::Short => 18,
        SubtitleLengthPreset::Standard => 24,
        SubtitleLengthPreset::Loose => 30,
    }
}

fn repair_alignment_drift(words: &mut [WordTokenDto], vad_segments: &[(f64, f64)]) -> DriftReport {
    let mut report = DriftReport::default();
    clamp_stretched_words(words, vad_segments, &mut report);
    snap_orphan_anchor_words(words, &mut report);
    report
}

fn clamp_stretched_words(
    words: &mut [WordTokenDto],
    vad_segments: &[(f64, f64)],
    report: &mut DriftReport,
) {
    let len = words.len();
    for i in 0..len {
        let start = words[i].start;
        let end = words[i].end;
        if !start.is_finite() || !end.is_finite() || end <= start {
            continue;
        }
        let chars = non_ws_char_count(&words[i].word).max(1);
        let max_dur = (chars as f64 * 0.55).max(2.2);
        let dur = end - start;
        if dur <= max_dur {
            continue;
        }

        let prev_gap = if i > 0 && words[i - 1].end.is_finite() {
            (start - words[i - 1].end).max(0.0)
        } else {
            f64::INFINITY
        };
        let next_gap = if i + 1 < len && words[i + 1].start.is_finite() {
            (words[i + 1].start - end).max(0.0)
        } else {
            f64::INFINITY
        };
        let target_dur = (chars as f64 * 0.25).clamp(0.45, max_dur);

        if next_gap <= 0.35 && prev_gap > 0.5 {
            let new_start = (end - target_dur).max(start);
            words[i].start = new_start;
            record_clamp(report, &words[i].word, start, end, new_start, end);
        } else if prev_gap <= 0.35 && next_gap > 0.5 {
            let new_end = (start + target_dur).min(end);
            words[i].end = new_end;
            record_clamp(report, &words[i].word, start, end, start, new_end);
        } else if prev_gap > 0.35 && next_gap > 0.35 {
            if let Some((vs, ve)) = find_compact_vad(start, end, max_dur, vad_segments) {
                words[i].start = vs;
                words[i].end = ve;
                record_clamp(report, &words[i].word, start, end, vs, ve);
            } else {
                let new_end = (start + target_dur).min(end);
                words[i].end = new_end;
                record_clamp(report, &words[i].word, start, end, start, new_end);
            }
        } else if dur > max_dur.max(4.0) {
            clamp_bridge_word(words, i, target_dur, report);
        }
    }
}

fn clamp_bridge_word(
    words: &mut [WordTokenDto],
    i: usize,
    target_dur: f64,
    report: &mut DriftReport,
) {
    let orig_s = words[i].start;
    let orig_e = words[i].end;
    let left_chars = contiguous_side_chars(words, i, true);
    let right_chars = contiguous_side_chars(words, i, false);

    if right_chars >= left_chars {
        let new_start = (orig_e - target_dur).max(orig_s);
        words[i].start = new_start;
        record_clamp(report, &words[i].word, orig_s, orig_e, new_start, orig_e);
        pull_short_left_prefix(words, i, report);
    } else {
        let new_end = (orig_s + target_dur).min(orig_e);
        words[i].end = new_end;
        record_clamp(report, &words[i].word, orig_s, orig_e, orig_s, new_end);
    }
}

fn contiguous_side_chars(words: &[WordTokenDto], idx: usize, go_left: bool) -> usize {
    let mut total = 0usize;
    let mut steps = 0usize;
    let mut cur = idx;
    while steps < 6 {
        let next = if go_left {
            if cur == 0 {
                break;
            }
            cur - 1
        } else {
            if cur + 1 >= words.len() {
                break;
            }
            cur + 1
        };
        let (a, b) = if go_left { (next, cur) } else { (cur, next) };
        if !words[a].end.is_finite() || !words[b].start.is_finite() {
            break;
        }
        if (words[b].start - words[a].end) > 0.45 {
            break;
        }
        if go_left && has_break_terminal_punctuation(&words[a].word) {
            break;
        }
        total += non_ws_char_count(&words[next].word);
        if !go_left && has_break_terminal_punctuation(&words[b].word) {
            break;
        }
        cur = next;
        steps += 1;
    }
    total
}

fn pull_short_left_prefix(words: &mut [WordTokenDto], anchor_idx: usize, report: &mut DriftReport) {
    if anchor_idx == 0 {
        return;
    }
    let mut group_start = anchor_idx;
    let mut group_chars = 0usize;
    let mut count = 0usize;
    while group_start > 0 && count < 3 {
        let prev = group_start - 1;
        let w = &words[prev];
        if has_break_terminal_punctuation(&w.word) || is_ja_pure_filler(&w.word) {
            break;
        }
        let dur = if w.start.is_finite() && w.end.is_finite() {
            (w.end - w.start).max(0.0)
        } else {
            0.0
        };
        if dur > 0.6 {
            break;
        }
        let c = non_ws_char_count(&w.word);
        if group_chars + c > 5 {
            break;
        }
        if count > 0 {
            let gap = words[group_start].start - w.end;
            if !gap.is_finite() || gap > 1.8 {
                break;
            }
        }
        group_start = prev;
        group_chars += c;
        count += 1;
    }
    if count == 0 {
        return;
    }
    let left_boundary_ok = group_start == 0
        || !words[group_start - 1].end.is_finite()
        || !words[group_start].start.is_finite()
        || (words[group_start].start - words[group_start - 1].end) >= 0.8
        || has_break_terminal_punctuation(&words[group_start - 1].word)
        || is_ja_pure_filler(&words[group_start - 1].word);
    if !left_boundary_ok {
        return;
    }
    let gap_to_anchor = words[anchor_idx].start - words[anchor_idx - 1].end;
    if !gap_to_anchor.is_finite() || gap_to_anchor <= 2.0 {
        return;
    }
    snap_word_group_before(words, group_start, anchor_idx, report);
}

fn record_clamp(
    report: &mut DriftReport,
    word: &str,
    old_s: f64,
    old_e: f64,
    new_s: f64,
    new_e: f64,
) {
    report.clamped += 1;
    report.logs.push(format!(
        "[DRIFT] clamp: '{word}' {old_s:.2}-{old_e:.2}s ({:.2}s) -> {new_s:.2}-{new_e:.2}s ({:.2}s)",
        old_e - old_s,
        new_e - new_s,
    ));
}

fn find_compact_vad(
    start: f64,
    end: f64,
    max_dur: f64,
    vad_segments: &[(f64, f64)],
) -> Option<(f64, f64)> {
    for &(vs, ve) in vad_segments {
        if ve <= start {
            continue;
        }
        if vs >= end {
            break;
        }
        let cs = start.max(vs);
        let ce = end.min(ve);
        let dur = ce - cs;
        if dur >= 0.15 && dur <= max_dur {
            return Some((cs, ce));
        }
    }
    None
}

fn is_orphan_verbal_tail(token: &str) -> bool {
    matches!(
        strip_token(token),
        "ない"
            | "ないよ"
            | "ないと"
            | "ないの"
            | "ないね"
            | "ないか"
            | "ちゃう"
            | "ちゃった"
            | "てた"
            | "てる"
            | "ます"
            | "ました"
            | "です"
            | "でした"
    )
}

fn snap_orphan_anchor_words(words: &mut [WordTokenDto], report: &mut DriftReport) {
    let len = words.len();
    for i in 0..len.saturating_sub(1) {
        let cur_end = words[i].end;
        let next_start = words[i + 1].start;
        if !cur_end.is_finite() || !next_start.is_finite() {
            continue;
        }
        let gap = next_start - cur_end;
        if gap <= ORPHAN_GAP_SEC {
            continue;
        }

        let left = words[i].word.as_str();
        let right = words[i + 1].word.as_str();
        let next2 = words.get(i + 2).map(|w| w.word.as_str()).unwrap_or("");
        if has_break_terminal_punctuation(left) || is_ja_pure_filler(left) {
            continue;
        }

        let bound_particle =
            is_line_start_bound_particle(right) && !is_split_ja_starter(right, next2);
        let name_suffix = is_ja_name_suffix_bind(left, right);
        let verbal_tail = is_orphan_verbal_tail(right);
        let ortho_tail = right
            .trim()
            .chars()
            .next()
            .is_some_and(is_ja_orthographic_tail_char);
        if !bound_particle && !name_suffix && !verbal_tail && !ortho_tail {
            continue;
        }

        // Allow pulling a short tight prefix group (1..=4 words, <=6 chars) when left-isolated.
        let mut group_start = i;
        let mut group_chars = non_ws_char_count(left);
        while group_start > 0 && (i - group_start) < 3 {
            let prev = group_start - 1;
            let prev_w = &words[prev];
            if has_break_terminal_punctuation(&prev_w.word) || is_ja_pure_filler(&prev_w.word) {
                break;
            }
            if !prev_w.end.is_finite() || !words[group_start].start.is_finite() {
                break;
            }
            if (words[group_start].start - prev_w.end) > 0.4 {
                break;
            }
            let c = non_ws_char_count(&prev_w.word);
            if group_chars + c > 6 {
                break;
            }
            group_start = prev;
            group_chars += c;
        }

        let left_isolated = group_start == 0
            || !words[group_start].start.is_finite()
            || !words[group_start - 1].end.is_finite()
            || (words[group_start].start - words[group_start - 1].end) >= 0.8
            || has_break_terminal_punctuation(&words[group_start - 1].word)
            || is_ja_pure_filler(&words[group_start - 1].word);
        if !left_isolated {
            continue;
        }

        snap_word_group_before(words, group_start, i + 1, report);
    }
}

fn snap_word_group_before(
    words: &mut [WordTokenDto],
    group_start: usize,
    target_idx: usize,
    report: &mut DriftReport,
) {
    if group_start >= target_idx || target_idx >= words.len() {
        return;
    }
    let prev_end = if group_start > 0 && words[group_start - 1].end.is_finite() {
        words[group_start - 1].end
    } else {
        0.0
    };
    let target_start = words[target_idx].start;
    let old_s = words[group_start].start;
    let old_e = words[target_idx - 1].end;
    let gap = target_start - old_e;

    let durs: Vec<f64> = words[group_start..target_idx]
        .iter()
        .map(|w| {
            let chars = non_ws_char_count(&w.word).max(1);
            (chars as f64 * 0.16).clamp(0.14, 0.75)
        })
        .collect();
    let total_dur: f64 = durs.iter().sum();
    let avail = (target_start - prev_end).max(0.0);
    let scale = if total_dur > avail && total_dur > 0.0 {
        avail / total_dur
    } else {
        1.0
    };
    let used = total_dur * scale;
    let mut cursor = (target_start - used).max(prev_end);
    let joined: String = words[group_start..target_idx]
        .iter()
        .map(|w| w.word.as_str())
        .collect();
    let target_word = words[target_idx].word.clone();

    for (offset, d) in durs.into_iter().enumerate() {
        let w = &mut words[group_start + offset];
        let step = d * scale;
        w.start = cursor;
        w.end = if group_start + offset + 1 == target_idx {
            target_start
        } else {
            (cursor + step).min(target_start)
        };
        cursor = w.end;
    }
    let new_s = words[group_start].start;
    let new_e = words[target_idx - 1].end;
    report.snapped += 1;
    report.logs.push(format!(
        "[DRIFT] snap: '{joined}' {old_s:.2}-{old_e:.2}s -> {new_s:.2}-{new_e:.2}s (before '{target_word}', gap={gap:.2}s)"
    ));
}

fn build_char_timings(words: &[WordTokenDto]) -> Vec<CharTiming> {
    let mut out: Vec<CharTiming> = Vec::new();
    for (orig_idx, w) in words.iter().enumerate() {
        let trimmed = w.word.trim();
        if trimmed.is_empty() {
            continue;
        }
        let w_chars: Vec<char> = trimmed.chars().collect();
        if let Some(prev) = out.last()
            && prev.ch.is_ascii_alphanumeric()
            && w_chars[0].is_ascii_alphanumeric()
        {
            out.push(CharTiming {
                ch: ' ',
                start: prev.end,
                end: prev.end,
                gap_after: 0.0,
                orig_word_idx: prev.orig_word_idx,
            });
        }
        let n = w_chars.len();
        let valid_time = w.start.is_finite() && w.end.is_finite() && w.end >= w.start;
        let dur = if valid_time { w.end - w.start } else { 0.0 };
        for (k, ch) in w_chars.into_iter().enumerate() {
            let (start, end) = if valid_time {
                let s = w.start + dur * (k as f64 / n as f64);
                let e = if k + 1 == n {
                    w.end
                } else {
                    w.start + dur * ((k + 1) as f64 / n as f64)
                };
                (s, e)
            } else {
                (w.start, w.end)
            };
            out.push(CharTiming {
                ch,
                start,
                end,
                gap_after: 0.0,
                orig_word_idx: orig_idx,
            });
        }
    }

    for i in 0..out.len().saturating_sub(1) {
        if out[i].orig_word_idx != out[i + 1].orig_word_idx
            && out[i].end.is_finite()
            && out[i + 1].start.is_finite()
        {
            out[i].gap_after = (out[i + 1].start - out[i].end).max(0.0);
        }
    }
    out
}

fn compute_global_budoux_cuts(chars: &[CharTiming]) -> HashSet<usize> {
    let mut text = String::with_capacity(chars.len() * 3);
    let mut byte_to_char = HashMap::with_capacity(chars.len() + 1);
    for (idx, item) in chars.iter().enumerate() {
        byte_to_char.insert(text.len(), idx);
        text.push(item.ch);
    }
    budoux::ja_boundaries(&text)
        .into_iter()
        .filter_map(|b| byte_to_char.get(&b).copied())
        .filter(|&k| k > 0 && k < chars.len())
        .collect()
}

fn is_standalone_short_ja_left(s: &str) -> bool {
    matches!(
        strip_token(s),
        "うん"
            | "はい"
            | "ええ"
            | "ああ"
            | "あら"
            | "ほら"
            | "もう"
            | "いや"
            | "あっ"
            | "えっ"
            | "うっ"
            | "まあ"
            | "そう"
            | "おっ"
            | "わあ"
            | "だめ"
            | "やだ"
            | "ねえ"
            | "ねぇ"
            | "なあ"
            | "なぁ"
            | "でも"
            | "ただ"
            | "ほい"
    )
}

fn is_bound_tail_after_cut(chars: &[CharTiming], pos: usize) -> bool {
    if pos >= chars.len() {
        return false;
    }
    let mut before_punct = String::new();
    for item in chars[pos..].iter().take(8) {
        if item.ch.is_whitespace() {
            continue;
        }
        if is_terminal_punct_char(item.ch)
            || matches!(item.ch, '、' | ',' | '，' | '…' | '・')
            || is_closing_punctuation(item.ch)
        {
            break;
        }
        before_punct.push(item.ch);
    }
    if before_punct.is_empty() {
        return true;
    }
    if matches!(
        before_punct.as_str(),
        "ね" | "よ"
            | "か"
            | "の"
            | "わ"
            | "さ"
            | "ぞ"
            | "ぜ"
            | "な"
            | "が"
            | "を"
            | "に"
            | "へ"
            | "と"
            | "で"
            | "や"
            | "は"
            | "も"
            | "て"
            | "た"
            | "だ"
            | "ます"
            | "です"
            | "さん"
            | "ちゃん"
            | "くん"
            | "様"
            | "君"
    ) {
        return true;
    }
    if before_punct.starts_with("ますます") {
        return false;
    }
    const BOUND_PREFIXES: &[&str] = &[
        "ません",
        "ました",
        "でした",
        "します",
        "しました",
        "しません",
        "ちゃう",
        "ちゃった",
        "じゃった",
        "なっちゃ",
        "なくなっ",
        "ないよ",
        "ないと",
        "ないの",
        "ないね",
        "ないか",
        "ている",
        "てる",
        "てた",
        "てない",
        "ないで",
        "ですね",
        "ですよ",
        "ですか",
        "ますね",
        "ますよ",
        "ますか",
        "さん",
        "ちゃん",
        "くん",
    ];
    BOUND_PREFIXES
        .iter()
        .any(|prefix| before_punct.starts_with(prefix))
        || (before_punct.starts_with("ます") && before_punct.chars().count() <= 3)
        || (before_punct.starts_with("です") && before_punct.chars().count() <= 3)
}

fn is_kimochi_ii_split(chars: &[CharTiming], k: usize) -> bool {
    let cut = k + 1;
    if cut >= chars.len() {
        return false;
    }
    let left_tail: String = chars[..cut]
        .iter()
        .rev()
        .filter(|c| !c.ch.is_whitespace())
        .take(3)
        .map(|c| c.ch)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    if !left_tail.ends_with("気持ち") {
        return false;
    }
    let right_head: String = chars[cut..]
        .iter()
        .filter(|c| !c.ch.is_whitespace())
        .take(2)
        .map(|c| c.ch)
        .collect();
    right_head == "いい"
}

fn ends_with_ja_sentence_predicate(chars: &[CharTiming], left_floor: usize, cut: usize) -> bool {
    let left_tail: String = chars[left_floor..cut]
        .iter()
        .rev()
        .filter(|c| !c.ch.is_whitespace())
        .take(5)
        .map(|c| c.ch)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    if left_tail.chars().count() < 3 {
        return false;
    }
    const PRED_SUFFIXES: &[&str] = &[
        "ました",
        "ません",
        "でした",
        "ます",
        "です",
        "ですね",
        "ですよ",
        "ですか",
        "ますね",
        "ますよ",
        "ますか",
        "ちゃった",
        "じゃった",
        "ちゃう",
        "でしょう",
        "でしょ",
        "ください",
        "なさい",
        "ないよ",
        "ないね",
        "ないの",
        "だよ",
        "だね",
        "よね",
        "のよ",
        "わよ",
        "わね",
        "たよ",
        "たね",
        "たの",
        "かな",
    ];
    PRED_SUFFIXES.iter().any(|suf| left_tail.ends_with(suf))
}

fn is_safe_pause_boundary(
    chars: &[CharTiming],
    global_offset: usize,
    budoux_cuts: &HashSet<usize>,
    k: usize,
    left_floor: usize,
) -> bool {
    let cut = k + 1;
    if cut >= chars.len() {
        return false;
    }
    if is_terminal_punct_boundary(chars, k) {
        return true;
    }
    let left_ch = chars[k].ch;
    let right_ch = chars[cut].ch;
    if is_opening_punctuation(left_ch)
        || is_line_start_forbidden_char(right_ch)
        || matches!(left_ch, 'っ' | 'ッ')
    {
        return false;
    }
    let is_comma_or_ws = matches!(left_ch, '、' | ',' | '，') || left_ch.is_whitespace();
    let is_budoux = budoux_cuts.contains(&(global_offset + cut));
    let is_predicate = ends_with_ja_sentence_predicate(chars, left_floor, cut);
    if !is_budoux && !is_comma_or_ws && !is_predicate {
        return false;
    }
    if is_bound_tail_after_cut(chars, cut) || is_kimochi_ii_split(chars, k) {
        return false;
    }
    if !is_comma_or_ws {
        let left_text: String = chars[left_floor..cut]
            .iter()
            .filter(|c| !c.ch.is_whitespace())
            .map(|c| c.ch)
            .collect();
        let left_len = left_text.chars().count();
        if left_len <= 2 && !is_standalone_short_ja_left(&left_text) {
            return false;
        }
    }
    true
}

fn split_safe_chunks(
    chars: &[CharTiming],
    budoux_cuts: &HashSet<usize>,
    pause_split_sec: f64,
    ignore_asr_punct: bool,
) -> Vec<(usize, usize, Option<CutReason>)> {
    if chars.is_empty() {
        return Vec::new();
    }
    let mut chunks = Vec::new();
    let mut start = 0usize;
    for i in 0..chars.len().saturating_sub(1) {
        let chunk_len = i + 1 - start;
        if !ignore_asr_punct && is_terminal_punct_boundary(chars, i) {
            if chunk_len >= SAFE_CHUNK_PUNCT_MIN_CHARS
                || chars[i].gap_after >= SAFE_CHUNK_PUNCT_PAUSE_SEC
            {
                chunks.push((start, i + 1, Some(CutReason::Punct { ch: chars[i].ch })));
                start = i + 1;
            }
            continue;
        }
        if chunk_len >= SAFE_CHUNK_UNPUNCT_MAX_CHARS
            && chars[i].gap_after >= pause_split_sec
            && is_safe_pause_boundary(chars, 0, budoux_cuts, i, start)
        {
            chunks.push((
                start,
                i + 1,
                Some(CutReason::Pause {
                    gap: chars[i].gap_after,
                }),
            ));
            start = i + 1;
        }
    }
    if start < chars.len() {
        chunks.push((start, chars.len(), None));
    }
    chunks
}

fn segment_safe_chunk(
    chunk: &[CharTiming],
    global_offset: usize,
    budoux_cuts: &HashSet<usize>,
    pause_split_sec: f64,
    sat_model: Option<&sat::SatModel>,
    tuning: &TuningConfig,
    max_chars: usize,
) -> Vec<CueSegment> {
    if chunk.is_empty() {
        return Vec::new();
    }
    let mut text = String::with_capacity(chunk.len() * 3);
    let mut end_bytes = Vec::with_capacity(chunk.len());
    let mut non_ws = 0usize;
    for item in chunk {
        text.push(item.ch);
        end_bytes.push(text.len());
        if !item.ch.is_whitespace() {
            non_ws += 1;
        }
    }

    let end_probs = if let Some(model) = sat_model
        && non_ws >= MIN_SAT_NON_WS_CHARS
    {
        model.predict_end_byte_probs(&text).unwrap_or_default()
    } else {
        HashMap::new()
    };

    segment_chunk_with_probs(
        chunk,
        global_offset,
        budoux_cuts,
        pause_split_sec,
        &end_bytes,
        &end_probs,
        tuning,
        max_chars,
    )
    .into_iter()
    .map(|seg| CueSegment {
        start: global_offset + seg.start,
        end: global_offset + seg.end,
        cut_after: seg.cut_after,
    })
    .collect()
}

fn starts_with_standalone_ja_starter(chunk: &[CharTiming], pos: usize) -> bool {
    let head: String = chunk[pos..]
        .iter()
        .take(4)
        .map(|c| c.ch)
        .filter(|c| !c.is_whitespace())
        .collect();
    head.starts_with("ねえ")
        || head.starts_with("ねぇ")
        || head.starts_with("なあ")
        || head.starts_with("なぁ")
        || head.starts_with("でも")
        || head.starts_with("だって")
        || head.starts_with("だから")
        || head.starts_with("だけど")
        || head.starts_with("はい")
        || head.starts_with("いいえ")
        || head.starts_with("いや")
        || head.starts_with("あの")
        || head.starts_with("えっ")
        || head.starts_with("まあ")
        || head.starts_with("じゃあ")
        || head.starts_with("それより")
}

fn chars_to_string(slice: &[CharTiming]) -> String {
    slice.iter().map(|c| c.ch).collect()
}

#[allow(clippy::too_many_arguments)]
fn segment_chunk_with_probs(
    chunk: &[CharTiming],
    global_offset: usize,
    budoux_cuts: &HashSet<usize>,
    pause_split_sec: f64,
    end_bytes: &[usize],
    end_probs: &HashMap<usize, f32>,
    tuning: &TuningConfig,
    max_chars: usize,
) -> Vec<CueSegment> {
    let n = chunk.len();
    if n == 0 {
        return Vec::new();
    }

    let threshold = tuning.sat_threshold;
    let mut cut_map: HashMap<usize, CutReason> = HashMap::new();
    let mut last_cut = 0usize;

    for k in 0..n.saturating_sub(1) {
        if !tuning.sat_ignore_asr_punct && is_terminal_punct_boundary(chunk, k) {
            let cut = k + 1;
            cut_map
                .entry(cut)
                .or_insert(CutReason::Punct { ch: chunk[k].ch });
            last_cut = last_cut.max(cut);
            continue;
        }

        let gap = chunk[k].gap_after;
        let prob = end_probs.get(&end_bytes[k]).copied().unwrap_or(0.0);
        if prob > 0.0 {
            let eff_threshold = if gap >= STARTER_PAUSE_SEC {
                (threshold * 0.25).max(0.05)
            } else if gap >= STRONG_PAUSE_SEC {
                (threshold * 0.32).max(0.06)
            } else if gap >= MEDIUM_PAUSE_SEC {
                (threshold * 0.65).max(0.12)
            } else {
                threshold
            };
            if prob >= eff_threshold
                && let Some(cut) = resolve_char_cut(chunk, k)
            {
                let cut_k = cut - 1;
                let pause_boosted = prob < threshold;
                let blocked_mid_word = is_kimochi_ii_split(chunk, cut_k)
                    || (pause_boosted
                        && !is_safe_pause_boundary(
                            chunk,
                            global_offset,
                            budoux_cuts,
                            cut_k,
                            last_cut,
                        ));
                if !blocked_mid_word {
                    cut_map.entry(cut).or_insert(CutReason::Sat {
                        prob,
                        threshold: eff_threshold,
                        gap,
                    });
                    last_cut = last_cut.max(cut);
                    continue;
                }
            }
        }

        if gap >= STARTER_PAUSE_SEC
            && starts_with_standalone_ja_starter(chunk, k + 1)
            && is_safe_pause_boundary(chunk, global_offset, budoux_cuts, k, last_cut)
        {
            let cut = k + 1;
            cut_map
                .entry(cut)
                .or_insert(CutReason::StarterPause { gap });
            last_cut = last_cut.max(cut);
            continue;
        }

        if gap >= pause_split_sec
            && is_safe_pause_boundary(chunk, global_offset, budoux_cuts, k, last_cut)
        {
            let cut = k + 1;
            cut_map.entry(cut).or_insert(CutReason::Pause { gap });
            last_cut = last_cut.max(cut);
        }
    }

    let mut cut_positions: Vec<usize> = cut_map.keys().copied().collect();
    cut_positions.sort_unstable();

    let mut sentences: Vec<(usize, usize, Option<CutReason>)> = Vec::new();
    let mut cursor = 0usize;
    for cut in cut_positions {
        if cut > cursor && cut < n {
            let reason = cut_map.remove(&cut);
            sentences.push((cursor, cut, reason));
            cursor = cut;
        }
    }
    if cursor < n {
        sentences.push((cursor, n, None));
    }

    let ctx = FoldCtx {
        end_bytes,
        end_probs,
        max_chars,
    };
    let mut final_segments = Vec::new();
    for (s_start, s_end, tail_reason) in sentences {
        let before_len = final_segments.len();
        fold_overlong_with_budoux(chunk, s_start, s_end, &ctx, &mut final_segments);
        if final_segments.len() > before_len
            && let Some(last) = final_segments.last_mut()
        {
            last.cut_after = tail_reason;
        }
    }
    final_segments
}

struct FoldCtx<'a> {
    end_bytes: &'a [usize],
    end_probs: &'a HashMap<usize, f32>,
    max_chars: usize,
}

fn is_terminal_punct_boundary(chunk: &[CharTiming], k: usize) -> bool {
    let cur = chunk[k].ch;
    let next = chunk[k + 1].ch;
    if is_terminal_punct_char(next) || is_closing_punctuation(next) {
        return false;
    }
    if is_terminal_punct_char(cur) {
        return true;
    }
    is_closing_punctuation(cur) && k > 0 && is_terminal_punct_char(chunk[k - 1].ch)
}

fn resolve_char_cut(chunk: &[CharTiming], candidate: usize) -> Option<usize> {
    let n = chunk.len();
    let mut pos = candidate;
    for _ in 0..=2 {
        if pos + 1 >= n {
            return None;
        }
        let left = chunk[pos].ch;
        let right = chunk[pos + 1].ch;
        let gap = chunk[pos].gap_after;

        if is_opening_punctuation(left) {
            return None;
        }
        if is_line_start_forbidden_char(right) {
            if gap < MEDIUM_PAUSE_SEC {
                pos += 1;
                continue;
            }
            return None;
        }
        if gap < MEDIUM_PAUSE_SEC && is_protected_compound_boundary(left, right) {
            return None;
        }
        return Some(pos + 1);
    }
    None
}

fn pick_best_fold_cut(
    chunk: &[CharTiming],
    start: usize,
    end: usize,
    budoux_cuts: &HashSet<usize>,
    ctx: &FoldCtx<'_>,
    word_boundary_only: bool,
) -> Option<(usize, CutReason)> {
    let seg_len = end - start;
    let ideal = if seg_len <= ctx.max_chars * 2 {
        seg_len as f64 / 2.0
    } else {
        (ctx.max_chars as f64 * 0.72).min(seg_len as f64 / 2.0)
    };

    let mut best: Option<(usize, f64, CutReason)> = None;
    for k in MIN_FOLD_SIDE_CHARS..=(seg_len - MIN_FOLD_SIDE_CHARS) {
        let left_item = &chunk[start + k - 1];
        let right_item = &chunk[start + k];
        if word_boundary_only && left_item.orig_word_idx == right_item.orig_word_idx {
            continue;
        }
        let left_ch = left_item.ch;
        let right_ch = right_item.ch;
        let gap = left_item.gap_after;
        let is_budoux = budoux_cuts.contains(&k);
        let is_comma = matches!(left_ch, '、' | ',' | '，');
        let is_safe_for_pause = is_budoux || is_comma;
        let is_pause = is_safe_for_pause && gap >= 0.35;
        let sat_prob = ctx
            .end_probs
            .get(&ctx.end_bytes[start + k - 1])
            .copied()
            .unwrap_or(0.0);

        if !is_budoux && !is_pause && !is_comma && sat_prob < 0.08 {
            continue;
        }
        if is_opening_punctuation(left_ch)
            || is_line_start_forbidden_char(right_ch)
            || matches!(left_ch, 'っ' | 'ッ')
        {
            continue;
        }
        if !is_comma
            && (is_kimochi_ii_split(chunk, start + k - 1)
                || is_bound_tail_after_cut(chunk, start + k))
        {
            continue;
        }
        if !is_budoux && !is_pause && is_protected_compound_boundary(left_ch, right_ch) {
            continue;
        }

        let mut score = 0.0f64;
        if is_budoux {
            score += 1.0;
        }
        if is_safe_for_pause {
            if gap >= 0.7 {
                score += 2.2;
            } else if gap >= 0.35 {
                score += 1.4;
            } else if gap >= 0.15 {
                score += 0.4;
            }
        }
        if is_comma {
            score += 0.8;
        }
        score += f64::from(sat_prob) * 3.0;
        score -= (k as f64 - ideal).abs() / (seg_len as f64).max(1.0) * 2.0;
        if k > ctx.max_chars {
            score -= 1.5;
        }

        if best.is_none_or(|(_, best_score, _)| score > best_score) {
            best = Some((
                k,
                score,
                CutReason::Budoux {
                    score,
                    gap,
                    sat_prob,
                },
            ));
        }
    }
    best.map(|(k, _, reason)| (k, reason))
}

fn fold_overlong_with_budoux(
    chunk: &[CharTiming],
    start: usize,
    end: usize,
    ctx: &FoldCtx<'_>,
    out: &mut Vec<CueSegment>,
) {
    let seg_len = end - start;
    if seg_len == 0 {
        return;
    }
    if seg_len <= ctx.max_chars || seg_len < MIN_FOLD_SIDE_CHARS * 2 {
        out.push(CueSegment {
            start,
            end,
            cut_after: None,
        });
        return;
    }

    let mut seg_text = String::with_capacity(seg_len * 3);
    let mut byte_to_local_char = HashMap::with_capacity(seg_len + 1);
    for (local_i, item) in chunk[start..end].iter().enumerate() {
        byte_to_local_char.insert(seg_text.len(), local_i);
        seg_text.push(item.ch);
    }
    let budoux_cuts: HashSet<usize> = budoux::ja_boundaries(&seg_text)
        .into_iter()
        .filter_map(|b| byte_to_local_char.get(&b).copied())
        .filter(|&k| k > 0 && k < seg_len)
        .collect();

    let picked = pick_best_fold_cut(chunk, start, end, &budoux_cuts, ctx, true)
        .or_else(|| pick_best_fold_cut(chunk, start, end, &budoux_cuts, ctx, false));

    let (split_k, split_reason) = if let Some(pair) = picked {
        pair
    } else {
        (
            fallback_hard_cut(chunk, start, end, ctx.max_chars),
            CutReason::HardFallback,
        )
    };

    if split_k == 0 || split_k >= seg_len {
        out.push(CueSegment {
            start,
            end,
            cut_after: None,
        });
        return;
    }

    let left_before = out.len();
    fold_overlong_with_budoux(chunk, start, start + split_k, ctx, out);
    if out.len() > left_before
        && let Some(left_last) = out.last_mut()
    {
        left_last.cut_after = Some(split_reason);
    }
    fold_overlong_with_budoux(chunk, start + split_k, end, ctx, out);
}

fn fallback_hard_cut(chunk: &[CharTiming], start: usize, end: usize, max_chars: usize) -> usize {
    let seg_len = end - start;
    let mut k = max_chars.min(seg_len.saturating_sub(1));
    while k > MIN_FOLD_SIDE_CHARS && is_line_start_forbidden_char(chunk[start + k].ch) {
        k -= 1;
    }
    k
}

fn island_content_weight(slice: &[CharTiming]) -> usize {
    let raw: String = slice
        .iter()
        .map(|c| c.ch)
        .filter(|c| {
            !c.is_whitespace()
                && !is_terminal_punct_char(*c)
                && !is_closing_punctuation(*c)
                && !is_opening_punctuation(*c)
                && !matches!(*c, '、' | ',' | '，' | '…' | '・' | '.')
        })
        .collect();
    if raw.is_empty() || is_ja_pure_filler(&raw) {
        return 0;
    }
    let chars_vec: Vec<char> = raw.chars().collect();
    let mut skip = 0usize;
    if chars_vec.len() >= 2 && chars_vec[0] == 'あ' && chars_vec[1] == 'あ' {
        while skip < chars_vec.len() && matches!(chars_vec[skip], 'あ' | 'ぁ' | 'っ' | 'ー') {
            skip += 1;
        }
    }
    chars_vec.len().saturating_sub(skip)
}

fn compact_intra_cue_drift(
    chars: &mut [CharTiming],
    segments: &[CueSegment],
    report: &mut DriftReport,
) {
    let total = chars.len();
    for seg in segments {
        if seg.end <= seg.start + 1 || seg.end > total {
            continue;
        }
        let mut islands: Vec<(usize, usize)> = Vec::new();
        let mut island_start = seg.start;
        let mut max_gap = 0.0f64;
        for (offset, item) in chars[seg.start..(seg.end - 1)].iter().enumerate() {
            let gap = item.gap_after;
            if gap >= INTRA_CUE_SHORT_ISLAND_GAP_SEC {
                let i = seg.start + offset;
                max_gap = max_gap.max(gap);
                islands.push((island_start, i + 1));
                island_start = i + 1;
            }
        }
        if islands.is_empty() {
            continue;
        }
        islands.push((island_start, seg.end));

        let min_weight = islands
            .iter()
            .map(|&(s, e)| island_content_weight(&chars[s..e]))
            .min()
            .unwrap_or(0);
        if max_gap < INTRA_CUE_DRIFT_GAP_SEC && min_weight > INTRA_CUE_SHORT_ISLAND_MAX_CHARS {
            continue;
        }

        let mut best_idx = 0usize;
        let mut best_key = (0usize, 0usize, 0u64);
        for (idx, &(s, e)) in islands.iter().enumerate() {
            let weight = island_content_weight(&chars[s..e]);
            let raw_len = chars[s..e].iter().filter(|c| !c.ch.is_whitespace()).count();
            let dur_ms = if chars[s].start.is_finite() && chars[e - 1].end.is_finite() {
                ((chars[e - 1].end - chars[s].start).max(0.0) * 1000.0) as u64
            } else {
                0
            };
            let key = (weight, raw_len, dur_ms);
            if key > best_key {
                best_key = key;
                best_idx = idx;
            }
        }

        let (anchor_s, anchor_e) = islands[best_idx];
        let anchor_start_ts = chars[anchor_s].start;
        let anchor_end_ts = chars[anchor_e - 1].end;
        if !anchor_start_ts.is_finite()
            || !anchor_end_ts.is_finite()
            || anchor_end_ts < anchor_start_ts
        {
            continue;
        }

        let old_s = chars[seg.start].start;
        let old_e = chars[seg.end - 1].end;

        if anchor_s > seg.start {
            let prev_end = if seg.start > 0 && chars[seg.start - 1].end.is_finite() {
                chars[seg.start - 1].end
            } else {
                0.0
            };
            let floor = prev_end.min(anchor_start_ts);
            let count = anchor_s - seg.start;
            let desired = (count as f64 * 0.14).clamp(0.14, 1.8);
            let used = desired.min((anchor_start_ts - floor).max(0.0));
            let start_cursor = anchor_start_ts - used;
            let step = used / count as f64;
            for offset in 0..count {
                let idx = seg.start + offset;
                chars[idx].start = start_cursor + step * offset as f64;
                chars[idx].end = if offset + 1 == count {
                    anchor_start_ts
                } else {
                    start_cursor + step * (offset + 1) as f64
                };
                chars[idx].gap_after = 0.0;
            }
        }

        if anchor_e < seg.end {
            let next_start = if seg.end < total && chars[seg.end].start.is_finite() {
                chars[seg.end].start
            } else {
                f64::INFINITY
            };
            let ceil = next_start.max(anchor_end_ts);
            let count = seg.end - anchor_e;
            let desired = (count as f64 * 0.14).clamp(0.14, 1.8);
            let used = desired.min((ceil - anchor_end_ts).max(0.0));
            let step = used / count as f64;
            chars[anchor_e - 1].gap_after = 0.0;
            for offset in 0..count {
                let idx = anchor_e + offset;
                chars[idx].start = anchor_end_ts + step * offset as f64;
                chars[idx].end = anchor_end_ts + step * (offset + 1) as f64;
                if offset + 1 < count {
                    chars[idx].gap_after = 0.0;
                }
            }
        }

        if seg.start > 0
            && chars[seg.start - 1].end.is_finite()
            && chars[seg.start].start.is_finite()
        {
            chars[seg.start - 1].gap_after =
                (chars[seg.start].start - chars[seg.start - 1].end).max(0.0);
        }
        if seg.end < total && chars[seg.end - 1].end.is_finite() && chars[seg.end].start.is_finite()
        {
            chars[seg.end - 1].gap_after = (chars[seg.end].start - chars[seg.end - 1].end).max(0.0);
        }

        let new_s = chars[seg.start].start;
        let new_e = chars[seg.end - 1].end;
        let text = chars_to_string(&chars[seg.start..seg.end]);
        report.compacted += 1;
        report.logs.push(format!(
            "[DRIFT] compact: '{text}' {old_s:.2}-{old_e:.2}s ({:.2}s) -> {new_s:.2}-{new_e:.2}s ({:.2}s)",
            (old_e - old_s).max(0.0),
            (new_e - new_s).max(0.0),
        ));
    }
}

fn emit_split_log(
    media_path: &str,
    chars: &[CharTiming],
    segments: &[CueSegment],
    drift: &DriftReport,
    cue_count: usize,
) {
    let mut pause_n = 0usize;
    let mut punct_n = 0usize;
    let mut sat_n = 0usize;
    let mut starter_n = 0usize;
    let mut budoux_n = 0usize;
    let mut hard_n = 0usize;

    for seg in segments {
        if let Some(ref reason) = seg.cut_after {
            match reason {
                CutReason::Pause { .. } => pause_n += 1,
                CutReason::Punct { .. } => punct_n += 1,
                CutReason::Sat { .. } => sat_n += 1,
                CutReason::StarterPause { .. } => starter_n += 1,
                CutReason::Budoux { .. } => budoux_n += 1,
                CutReason::HardFallback => hard_n += 1,
            }
        }
    }

    let summary = format!(
        "simple_ja: cues={cue_count} pause={pause_n} punct={punct_n} sat={sat_n} starter={starter_n} budoux={budoux_n} fallback={hard_n} drift_clamped={} drift_snapped={} drift_compacted={}",
        drift.clamped, drift.snapped, drift.compacted
    );
    trace_log(&summary);

    let mut body = String::with_capacity(segments.len() * 96 + drift.logs.len() * 80);
    let _ = writeln!(body, "# {summary}");
    for line in &drift.logs {
        let _ = writeln!(body, "{line}");
    }
    for (idx, pair) in segments.windows(2).enumerate() {
        let left = &pair[0];
        let right = &pair[1];
        let l_end = chars[left.end - 1].end;
        let r_start = chars[right.start].start;
        let gap = if l_end.is_finite() && r_start.is_finite() {
            (r_start - l_end).max(0.0)
        } else {
            0.0
        };
        let reason = left
            .cut_after
            .as_ref()
            .map(CutReason::tag)
            .unwrap_or_else(|| "Unknown".to_string());
        let l_text = chars_to_string(&chars[left.start..left.end]);
        let r_text = chars_to_string(&chars[right.start..right.end]);
        let _ = writeln!(
            body,
            "{:03} -> {:03} | {} -> {} (gap={gap:.2}s) | {reason:<34} | {l_text}  |  {r_text}",
            idx + 1,
            idx + 2,
            format_ts(l_end),
            format_ts(r_start),
        );
    }

    let media = Path::new(media_path);
    if let Some(parent) = media.parent()
        && !parent.as_os_str().is_empty()
        && parent.is_dir()
    {
        let stem = media
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("oneasr");
        let _ = std::fs::write(parent.join(format!("{stem}.splits.log")), &body);
    }

    if let Ok(mut slot) = LAST_SPLIT_LOG.lock() {
        *slot = Some(body);
    }
}

fn format_ts(sec: f64) -> String {
    if !sec.is_finite() || sec < 0.0 {
        return "00:00:00.000".to_string();
    }
    let ms_total = (sec * 1000.0).round() as u64;
    let ms = ms_total % 1000;
    let s_total = ms_total / 1000;
    let s = s_total % 60;
    let m = (s_total / 60) % 60;
    let h = s_total / 3600;
    format!("{h:02}:{m:02}:{s:02}.{ms:03}")
}

fn rebuild_words_and_spans(
    chars: &[CharTiming],
    cue_ranges: &[(usize, usize)],
) -> (Vec<WordTokenDto>, Vec<(usize, usize)>) {
    let mut out_words = Vec::new();
    let mut spans = Vec::new();

    for &(c_start, c_end) in cue_ranges {
        let slice = &chars[c_start..c_end];
        if slice.iter().all(|c| c.ch.is_whitespace()) {
            continue;
        }
        let span_start = out_words.len();
        let mut idx = 0usize;
        while idx < slice.len() {
            let group_word = slice[idx].orig_word_idx;
            let mut text = String::new();
            let first_start = slice[idx].start;
            let mut last_end = slice[idx].end;
            while idx < slice.len() && slice[idx].orig_word_idx == group_word {
                text.push(slice[idx].ch);
                last_end = slice[idx].end;
                idx += 1;
            }
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                out_words.push(WordTokenDto {
                    start: first_start,
                    end: last_end,
                    word: trimmed.to_string(),
                });
            }
        }
        if out_words.len() > span_start {
            spans.push((span_start, out_words.len() - 1));
        }
    }

    (out_words, spans)
}

fn non_ws_char_count(s: &str) -> usize {
    s.chars().filter(|c| !c.is_whitespace()).count()
}

fn is_terminal_punct_char(c: char) -> bool {
    matches!(c, '。' | '？' | '！' | '?' | '!')
}

fn is_ja_orthographic_tail_char(c: char) -> bool {
    const TAILS: &str = "ーｰぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮ";
    TAILS.contains(c)
}

fn is_line_start_forbidden_char(c: char) -> bool {
    is_closing_punctuation(c)
        || is_ja_orthographic_tail_char(c)
        || matches!(
            c,
            '。' | '、' | '，' | '？' | '！' | '?' | '!' | ',' | '.' | '…' | '・'
        )
}

fn is_protected_compound_boundary(left: char, right: char) -> bool {
    if left.is_ascii_alphanumeric() && right.is_ascii_alphanumeric() {
        return true;
    }
    if is_cjk_ideograph(left) && is_cjk_ideograph(right) {
        return true;
    }
    if is_katakana_char(left) && is_katakana_char(right) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sentence_boundary::boundary_rules::collapse_ja_filler_runs_text;

    fn wt(word: &str, start: f64, end: f64) -> WordTokenDto {
        WordTokenDto {
            start,
            end,
            word: word.to_string(),
        }
    }

    #[test]
    fn repair_drift_snaps_orphan_honorific_and_clamps_bridge_word() {
        let mut words = vec![
            wt("ああ。", 10.00, 11.45),
            wt("僕", 18.10, 18.25),
            wt("実は", 18.26, 18.45),
            wt("お", 18.46, 18.51),
            wt("母", 18.52, 18.61),
            wt("さん", 34.63, 34.87),
            wt("を", 34.87, 34.95),
            wt("いいでしょ。", 476.00, 477.00),
            wt("だ", 480.00, 480.09),
            wt("って", 481.44, 481.45),
            wt("別れる", 481.46, 500.09),
            wt("なんて", 500.09, 500.40),
            wt("言う", 500.40, 500.49),
            wt("から", 500.49, 500.97),
            wt("お母さん。", 501.13, 501.45),
        ];

        let report = repair_alignment_drift(&mut words, &[]);

        // "僕実はお母" snaps right before "さん" (34.63)
        assert!((words[4].end - 34.63).abs() < 1e-6);
        assert!(words[1].start >= 33.0 && words[1].start < words[4].end);
        // "別れる" (18.63s bridge word) shrinks close to 500.09, pulling "だ"+"って" with it
        assert!(words[10].end - words[10].start <= 1.2);
        assert!((words[10].end - 500.09).abs() < 1e-6);
        assert!((words[9].end - words[10].start).abs() < 1e-6);
        assert!(report.clamped >= 1 && report.snapped >= 2);
    }

    #[test]
    fn starter_pause_splits_before_nee_even_under_3s_chunk_gate() {
        let words = vec![
            wt("佐治", 89.43, 89.91),
            wt("と", 89.92, 90.07),
            wt("申し", 90.08, 90.30),
            wt("ます", 90.31, 90.62),
            wt("ねえ", 93.41, 94.19),
            wt("お父さん", 94.30, 95.23),
        ];
        let chars = build_char_timings(&words);
        let budoux_cuts = compute_global_budoux_cuts(&chars);
        let mut text = String::new();
        let mut end_bytes = Vec::new();
        for c in &chars {
            text.push(c.ch);
            end_bytes.push(text.len());
        }
        let probs = HashMap::new();
        let tuning = TuningConfig::default();
        let segs = segment_chunk_with_probs(
            &chars,
            0,
            &budoux_cuts,
            3.0,
            &end_bytes,
            &probs,
            &tuning,
            24,
        );
        assert_eq!(segs.len(), 2);
        let first: String = chars[segs[0].start..segs[0].end]
            .iter()
            .map(|c| c.ch)
            .collect();
        let second: String = chars[segs[1].start..segs[1].end]
            .iter()
            .map(|c| c.ch)
            .collect();
        assert_eq!(first, "佐治と申します");
        assert_eq!(second, "ねえお父さん");
    }

    #[test]
    fn budoux_fold_prefers_word_boundary_and_never_splits_yatsu() {
        let words = vec![
            wt("それ", 0.0, 0.3),
            wt("が", 0.3, 0.4),
            wt("エッチ", 0.4, 0.7),
            wt("な", 0.7, 0.8),
            wt("やつ", 0.8, 1.0),
            wt("な", 1.0, 1.1),
            wt("ん", 1.1, 1.2),
            wt("じゃ", 1.2, 1.3),
            wt("ない", 1.3, 1.5),
            wt("か", 1.5, 1.6),
            wt("って", 1.6, 1.8),
            wt("みんな", 1.8, 2.1),
            wt("で", 2.1, 2.2),
            wt("話し", 2.2, 2.5),
            wt("た", 2.5, 2.6),
            wt("の。", 2.6, 2.8),
        ];
        let chars = build_char_timings(&words);
        let budoux_cuts = compute_global_budoux_cuts(&chars);
        let mut text = String::new();
        let mut end_bytes = Vec::new();
        for c in &chars {
            text.push(c.ch);
            end_bytes.push(text.len());
        }
        let probs = HashMap::new();
        let tuning = TuningConfig::default();
        let segs = segment_chunk_with_probs(
            &chars,
            0,
            &budoux_cuts,
            3.0,
            &end_bytes,
            &probs,
            &tuning,
            24,
        );
        assert_eq!(segs.len(), 2);
        let first: String = chars[segs[0].start..segs[0].end]
            .iter()
            .map(|c| c.ch)
            .collect();
        assert!(!first.ends_with('や'), "must not split やつ: {first}");
    }

    #[test]
    fn collapse_ja_filler_runs_collapses_short_and_long_asr_loops() {
        let loop1 = "うんああうんああうんああうんああうんああ";
        let out1 = collapse_ja_filler_runs_text(loop1);
        assert_eq!(out1, "うんああうんああ");

        let loop2 = "気持ちいい気持ちいい気持ちいい気持ちいい";
        let out2 = collapse_ja_filler_runs_text(loop2);
        assert_eq!(out2, "気持ちいい気持ちいい");

        let unit = "赤い血ああダメだって";
        let long_loop = format!("{unit}{unit}{unit}{unit}");
        let expected_long = format!("{unit}{unit}");
        assert_eq!(collapse_ja_filler_runs_text(&long_loop), expected_long);

        let out3 = collapse_ja_filler_runs_text("ドキドキする");
        assert_eq!(out3, "ドキドキする");
        assert_eq!(collapse_ja_filler_runs_text("101010"), "101010");
    }

    #[test]
    fn end_to_end_simple_neural_ja_bypasses_legacy_rules() {
        use crate::sentence_boundary::build_source_sentences_from_words_with_tuning;

        let req = SentenceBoundaryRequest {
            task_id: "test".to_string(),
            media_path: "test.wav".to_string(),
            source_lang: "ja".to_string(),
            subtitle_length_preset: "standard".to_string(),
            words: vec![
                wt("先っぽ", 0.0, 0.4),
                wt("から", 0.4, 0.6),
                wt("何", 0.6, 0.8),
                wt("か", 0.8, 0.9),
                wt("出てきた", 0.9, 1.4),
                wt("わよ", 1.4, 1.7),
            ],
            vad_speech_segments: vec![(0.0, 2.0)],
            vad_refine: true,
        };
        let tuning = TuningConfig {
            simple_neural_ja: true,
            use_sat: false,
            ..TuningConfig::default()
        };
        let out = build_source_sentences_from_words_with_tuning(req, &tuning).unwrap();
        assert_eq!(out.translation_sentences.len(), 1);
        let got = out.translation_sentences[0].text.as_str();
        assert_eq!(got, "先っぽから何か出てきたわよ");
    }

    #[test]
    fn word_protected_pause_prevents_mid_word_splits_and_compacts_drift() {
        use crate::sentence_boundary::build_source_sentences_from_words_with_tuning;

        let req = SentenceBoundaryRequest {
            task_id: "test-drift".to_string(),
            media_path: "test.wav".to_string(),
            source_lang: "ja".to_string(),
            subtitle_length_preset: "standard".to_string(),
            words: vec![
                wt("お", 10.00, 10.08),
                wt("い", 16.56, 16.64),
                wt("しい?", 16.88, 17.04),
                wt("すいません、", 30.00, 30.50),
                wt("突", 30.60, 30.80),
                wt("然", 30.80, 30.90),
                wt("失", 30.98, 31.46),
                wt("礼", 35.30, 35.38),
                wt("します。", 38.66, 38.90),
                wt("イ", 50.00, 50.24),
                wt("ケ", 53.28, 53.44),
                wt("メ", 56.96, 57.04),
                wt("ンだと思います。", 57.04, 58.10),
                wt("大", 70.00, 70.20),
                wt("丈夫", 70.20, 70.50),
                wt("かも", 70.50, 70.80),
                wt("しれ", 70.80, 71.10),
                wt("ない", 71.10, 71.40),
                wt("です", 71.40, 71.80),
                wt("よ。", 89.96, 90.12),
                wt("気持ち", 100.00, 100.40),
                wt("いい。", 105.68, 105.98),
            ],
            vad_speech_segments: vec![(0.0, 120.0)],
            vad_refine: true,
        };
        let tuning = TuningConfig {
            simple_neural_ja: true,
            use_sat: false,
            vad_refine_gap_split_sec: 3.0,
            ..TuningConfig::default()
        };
        let out = build_source_sentences_from_words_with_tuning(req, &tuning).unwrap();
        let texts: Vec<&str> = out
            .translation_sentences
            .iter()
            .map(|s| s.text.as_str())
            .collect();
        let expected = vec![
            "おいしい?",
            "すいません、突然失礼します。",
            "イケメンだと思います。",
            "大丈夫かもしれないですよ。",
            "気持ちいい。",
        ];
        assert_eq!(texts, expected);
        for sent in &out.translation_sentences {
            let dur_ms = sent.end_ms - sent.start_ms;
            assert!(
                dur_ms <= 3500,
                "intra-cue drift must be compacted for '{}': {dur_ms}ms",
                sent.text
            );
        }
    }

    #[test]
    fn safe_pause_still_splits_distinct_unpunctuated_clauses() {
        use crate::sentence_boundary::build_source_sentences_from_words_with_tuning;

        let req = SentenceBoundaryRequest {
            task_id: "test-pause".to_string(),
            media_path: "test.wav".to_string(),
            source_lang: "ja".to_string(),
            subtitle_length_preset: "standard".to_string(),
            words: vec![
                wt("よろしくお願い", 1.00, 1.80),
                wt("します", 1.80, 2.20),
                wt("いただきます。", 15.15, 16.00),
            ],
            vad_speech_segments: vec![(0.0, 20.0)],
            vad_refine: true,
        };
        let tuning = TuningConfig {
            simple_neural_ja: true,
            use_sat: false,
            vad_refine_gap_split_sec: 3.0,
            ..TuningConfig::default()
        };
        let out = build_source_sentences_from_words_with_tuning(req, &tuning).unwrap();
        let texts: Vec<&str> = out
            .translation_sentences
            .iter()
            .map(|s| s.text.as_str())
            .collect();
        let expected = vec!["よろしくお願いします", "いただきます。"];
        assert_eq!(texts, expected);
    }

    #[test]
    fn budoux_fold_ignores_mid_word_drift_gap_and_folds_at_comma() {
        use crate::sentence_boundary::build_source_sentences_from_words_with_tuning;

        let req = SentenceBoundaryRequest {
            task_id: "test-fold-drift".to_string(),
            media_path: "test.wav".to_string(),
            source_lang: "ja".to_string(),
            subtitle_length_preset: "standard".to_string(),
            words: vec![
                wt("来て、", 10.0, 10.5),
                wt("私に一番最初にちょうだい、", 10.5, 12.5),
                wt("もう我慢でき", 12.5, 13.5),
                wt("なくなっちゃった。", 39.45, 40.5),
            ],
            vad_speech_segments: vec![(0.0, 45.0)],
            vad_refine: true,
        };
        let tuning = TuningConfig {
            simple_neural_ja: true,
            use_sat: false,
            vad_refine_gap_split_sec: 3.0,
            ..TuningConfig::default()
        };
        let out = build_source_sentences_from_words_with_tuning(req, &tuning).unwrap();
        let texts: Vec<&str> = out
            .translation_sentences
            .iter()
            .map(|s| s.text.as_str())
            .collect();
        let expected = vec![
            "来て、私に一番最初にちょうだい、",
            "もう我慢できなくなっちゃった。",
        ];
        assert_eq!(texts, expected);
        let second = &out.translation_sentences[1];
        let second_dur_ms = second.end_ms - second.start_ms;
        assert!(
            second_dur_ms <= 3500,
            "second cue drift must be compacted for '{}': {second_dur_ms}ms",
            second.text
        );
    }
}
