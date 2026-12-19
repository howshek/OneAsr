use std::collections::{HashMap, HashSet};

use rayon::prelude::*;

use crate::settings::TuningConfig;
use crate::subtitle::text_rules::has_break_terminal_punctuation;

use super::WordTokenDto;
use super::assembly::{
    build_boundaries_from_split_points, build_micro_chunks, build_sentences_from_word_spans,
};
use super::boundary_rules::{
    is_closing_punctuation, is_ja_pure_filler, is_line_start_bound_particle,
    is_opening_punctuation, is_split_ja_starter,
};
use super::budoux;
use super::preset::{SubtitleLengthPreset, subtitle_length_preset_from_id};
use super::sat;
use super::types::{SentenceBoundaryRequest, SourceSentenceStep2, SplitReason};
use super::vad_align;

const MIN_SAT_NON_WS_CHARS: usize = 6;
const STRONG_PAUSE_SEC: f64 = 0.9;
const MEDIUM_PAUSE_SEC: f64 = 0.45;
const ORPHAN_GAP_SEC: f64 = 2.5;
const MIN_FOLD_SIDE_CHARS: usize = 3;

#[derive(Debug, Clone)]
struct CharTiming {
    ch: char,
    start: f64,
    end: f64,
    gap_after: f64,
    orig_word_idx: usize,
}

pub(super) fn build_simple_neural_ja_sentences(
    request: SentenceBoundaryRequest,
    mut words: Vec<WordTokenDto>,
    tuning: &TuningConfig,
) -> Result<SourceSentenceStep2, String> {
    if words.is_empty() {
        return Err("words is empty".to_string());
    }

    repair_alignment_drift(&mut words, &request.vad_speech_segments);

    let chars = build_char_timings(&words);
    if chars.is_empty() {
        return Err("words is empty".to_string());
    }

    let pause_split_sec = if request.vad_refine {
        tuning.vad_refine_gap_split_sec
    } else {
        f64::INFINITY
    };
    let pause_chunks = split_pause_chunks(&chars, pause_split_sec);
    let preset = subtitle_length_preset_from_id(&request.subtitle_length_preset);
    let max_chars = max_chars_for_preset(preset);
    let sat_model = sat::load_cached_sat_model(tuning);

    let cue_ranges: Vec<(usize, usize)> = pause_chunks
        .par_iter()
        .flat_map(|&(c_start, c_end)| {
            segment_pause_chunk(
                &chars[c_start..c_end],
                c_start,
                sat_model.as_deref(),
                tuning,
                max_chars,
            )
        })
        .collect();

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

pub(super) fn repair_alignment_drift(words: &mut [WordTokenDto], vad_segments: &[(f64, f64)]) {
    clamp_stretched_words(words, vad_segments);
    snap_orphan_anchor_words(words);
}

fn clamp_stretched_words(words: &mut [WordTokenDto], vad_segments: &[(f64, f64)]) {
    let len = words.len();
    for i in 0..len {
        let start = words[i].start;
        let end = words[i].end;
        if !start.is_finite() || !end.is_finite() || end <= start {
            continue;
        }
        let chars = non_ws_char_count(&words[i].word).max(1);
        let max_dur = (chars as f64 * 0.55).max(2.2);
        if end - start <= max_dur {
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
            words[i].start = (end - target_dur).max(start);
        } else if prev_gap <= 0.35 && next_gap > 0.5 {
            words[i].end = (start + target_dur).min(end);
        } else if prev_gap > 0.35 && next_gap > 0.35 {
            if let Some((vs, ve)) = find_compact_vad(start, end, max_dur, vad_segments) {
                words[i].start = vs;
                words[i].end = ve;
            } else {
                words[i].end = (start + target_dur).min(end);
            }
        }
    }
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

fn snap_orphan_anchor_words(words: &mut [WordTokenDto]) {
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
        let ortho_tail = right
            .trim()
            .chars()
            .next()
            .is_some_and(is_ja_orthographic_tail_char);
        if !bound_particle && !ortho_tail {
            continue;
        }

        let prev_end = if i > 0 && words[i - 1].end.is_finite() {
            words[i - 1].end
        } else {
            0.0
        };
        let left_isolated = i == 0
            || !words[i].start.is_finite()
            || !words[i - 1].end.is_finite()
            || (words[i].start - words[i - 1].end) >= 0.8
            || has_break_terminal_punctuation(&words[i - 1].word)
            || is_ja_pure_filler(&words[i - 1].word);
        if !left_isolated {
            continue;
        }

        let chars = non_ws_char_count(left).max(1);
        let est_dur = (chars as f64 * 0.16).clamp(0.18, 0.85);
        let new_end = next_start;
        let new_start = (new_end - est_dur).max(prev_end).min(new_end);
        words[i].start = new_start;
        words[i].end = new_end;
    }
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

fn split_pause_chunks(chars: &[CharTiming], pause_split_sec: f64) -> Vec<(usize, usize)> {
    if chars.is_empty() {
        return Vec::new();
    }
    let mut chunks = Vec::new();
    let mut start = 0usize;
    for i in 0..chars.len().saturating_sub(1) {
        if chars[i].gap_after >= pause_split_sec
            && !is_line_start_forbidden_char(chars[i + 1].ch)
            && !is_opening_punctuation(chars[i].ch)
        {
            chunks.push((start, i + 1));
            start = i + 1;
        }
    }
    if start < chars.len() {
        chunks.push((start, chars.len()));
    }
    chunks
}

fn segment_pause_chunk(
    chunk: &[CharTiming],
    global_offset: usize,
    sat_model: Option<&sat::SatModel>,
    tuning: &TuningConfig,
    max_chars: usize,
) -> Vec<(usize, usize)> {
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

    segment_chunk_with_probs(chunk, &end_bytes, &end_probs, tuning, max_chars)
        .into_iter()
        .map(|(s, e)| (global_offset + s, global_offset + e))
        .collect()
}

fn segment_chunk_with_probs(
    chunk: &[CharTiming],
    end_bytes: &[usize],
    end_probs: &HashMap<usize, f32>,
    tuning: &TuningConfig,
    max_chars: usize,
) -> Vec<(usize, usize)> {
    let n = chunk.len();
    if n == 0 {
        return Vec::new();
    }

    let threshold = tuning.sat_threshold;
    let mut cuts = Vec::new();

    for k in 0..n.saturating_sub(1) {
        if !tuning.sat_ignore_asr_punct && is_terminal_punct_boundary(chunk, k) {
            cuts.push(k + 1);
            continue;
        }

        let prob = end_probs.get(&end_bytes[k]).copied().unwrap_or(0.0);
        if prob <= 0.0 {
            continue;
        }
        let gap = chunk[k].gap_after;
        let eff_threshold = if gap >= STRONG_PAUSE_SEC {
            (threshold * 0.32).max(0.06)
        } else if gap >= MEDIUM_PAUSE_SEC {
            (threshold * 0.65).max(0.12)
        } else {
            threshold
        };
        if prob >= eff_threshold
            && let Some(cut) = resolve_char_cut(chunk, k)
        {
            cuts.push(cut);
        }
    }

    cuts.sort_unstable();
    cuts.dedup();

    let mut sentences = Vec::new();
    let mut cursor = 0usize;
    for cut in cuts {
        if cut > cursor && cut < n {
            sentences.push((cursor, cut));
            cursor = cut;
        }
    }
    if cursor < n {
        sentences.push((cursor, n));
    }

    let ctx = FoldCtx {
        end_bytes,
        end_probs,
        max_chars,
    };
    let mut final_ranges = Vec::new();
    for (s_start, s_end) in sentences {
        fold_overlong_with_budoux(chunk, s_start, s_end, &ctx, &mut final_ranges);
    }
    final_ranges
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

fn fold_overlong_with_budoux(
    chunk: &[CharTiming],
    start: usize,
    end: usize,
    ctx: &FoldCtx<'_>,
    out: &mut Vec<(usize, usize)>,
) {
    let seg_len = end - start;
    if seg_len == 0 {
        return;
    }
    if seg_len <= ctx.max_chars || seg_len < MIN_FOLD_SIDE_CHARS * 2 {
        out.push((start, end));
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

    let ideal = if seg_len <= ctx.max_chars * 2 {
        seg_len as f64 / 2.0
    } else {
        (ctx.max_chars as f64 * 0.72).min(seg_len as f64 / 2.0)
    };

    let mut best: Option<(usize, f64)> = None;
    for k in MIN_FOLD_SIDE_CHARS..=(seg_len - MIN_FOLD_SIDE_CHARS) {
        let left_ch = chunk[start + k - 1].ch;
        let right_ch = chunk[start + k].ch;
        let gap = chunk[start + k - 1].gap_after;
        let is_budoux = budoux_cuts.contains(&k);
        let is_comma = matches!(left_ch, '、' | ',' | '，');
        let is_pause = gap >= 0.35;
        let sat_prob = ctx
            .end_probs
            .get(&ctx.end_bytes[start + k - 1])
            .copied()
            .unwrap_or(0.0);

        if !is_budoux && !is_pause && !is_comma && sat_prob < 0.08 {
            continue;
        }
        if is_opening_punctuation(left_ch) || is_line_start_forbidden_char(right_ch) {
            continue;
        }
        if !is_budoux && !is_pause && is_protected_compound_boundary(left_ch, right_ch) {
            continue;
        }

        let mut score = 0.0f64;
        if is_budoux {
            score += 1.0;
        }
        if gap >= 0.7 {
            score += 2.2;
        } else if gap >= 0.35 {
            score += 1.4;
        } else if gap >= 0.15 {
            score += 0.4;
        }
        if is_comma {
            score += 0.8;
        }
        score += f64::from(sat_prob) * 3.0;
        score -= (k as f64 - ideal).abs() / (seg_len as f64).max(1.0) * 2.0;
        if k > ctx.max_chars {
            score -= 1.5;
        }

        if best.is_none_or(|(_, best_score)| score > best_score) {
            best = Some((k, score));
        }
    }

    let split_k = if let Some((k, _)) = best {
        k
    } else {
        fallback_hard_cut(chunk, start, end, ctx.max_chars)
    };

    if split_k == 0 || split_k >= seg_len {
        out.push((start, end));
        return;
    }

    fold_overlong_with_budoux(chunk, start, start + split_k, ctx, out);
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
    fn repair_drift_snaps_orphan_anchor_and_clamps_stretched_words() {
        let mut words = vec![
            wt("ああ。", 4575.45, 4576.90),
            wt("こんな", 4584.51, 4584.61),
            wt("に", 4608.37, 4608.53),
            wt("ぬれ", 4608.53, 4608.60),
            wt("ちゃっ", 4609.00, 4609.17),
            wt("た。", 4609.58, 4609.85),
            wt("うれしい。", 4620.00, 4640.42),
            wt("そんな", 4650.00, 4662.94),
            wt("こと。", 4662.94, 4663.10),
        ];
        let vad = vec![(4619.90, 4620.65), (4662.00, 4663.30)];

        repair_alignment_drift(&mut words, &vad);

        // "こんな" snaps right before "に" (4608.37) instead of 23.8s earlier
        assert!((words[1].end - 4608.37).abs() < 1e-6);
        assert!(words[1].start >= 4607.5 && words[1].start < words[1].end);
        // "うれしい。" (20.42s) snaps to compact overlapping VAD segment (4620.00..4620.65)
        assert!((words[6].start - 4620.00).abs() < 1e-6);
        assert!((words[6].end - 4620.65).abs() < 1e-6);
        // "そんな" (12.94s attached to "こと。") pulls its start close to 4662.94
        assert!(words[7].end - words[7].start <= 1.2);
        assert!((words[7].end - 4662.94).abs() < 1e-6);
    }

    #[test]
    fn pause_chunking_splits_across_long_silence_before_nee() {
        let words = vec![
            wt("佐治", 89.43, 89.91),
            wt("と", 89.92, 90.07),
            wt("申し", 90.08, 90.30),
            wt("ます", 90.31, 90.62),
            wt("ねえ", 93.48, 94.19),
            wt("お", 94.30, 94.36),
            wt("父", 94.36, 94.70),
            wt("さん", 94.70, 95.23),
        ];
        let chars = build_char_timings(&words);
        let chunks = split_pause_chunks(&chars, 1.4);
        assert_eq!(chunks.len(), 2);
        let first: String = chars[chunks[0].0..chunks[0].1]
            .iter()
            .map(|c| c.ch)
            .collect();
        let second: String = chars[chunks[1].0..chunks[1].1]
            .iter()
            .map(|c| c.ch)
            .collect();
        assert_eq!(first, "佐治と申します");
        assert_eq!(second, "ねえお父さん");
    }

    #[test]
    fn char_level_sat_splits_fused_and_split_nagisa_tokens_cleanly() {
        let words = vec![
            wt("持ってきてない", 10.0, 11.0),
            wt("しもう", 11.0, 11.9),
            wt("かけてくる", 12.0, 12.8),
            wt("で", 13.5, 13.7),
            wt("も", 13.7, 13.9),
            wt("大丈夫", 13.9, 14.5),
        ];
        let chars = build_char_timings(&words);
        let mut text = String::new();
        let mut end_bytes = Vec::new();
        for c in &chars {
            text.push(c.ch);
            end_bytes.push(text.len());
        }
        let mut probs = HashMap::new();
        // Fire inside fused "しもう" right after "し" (char index 7)
        probs.insert(end_bytes[7], 0.85);
        // Fire after "かけてくる" (char index 14) with 0.7s pause + weak 0.18 prob (< 0.25)
        probs.insert(end_bytes[14], 0.18);

        let tuning = TuningConfig::default();
        let ranges = segment_chunk_with_probs(&chars, &end_bytes, &probs, &tuning, 24);
        let lines: Vec<String> = ranges
            .iter()
            .map(|&(s, e)| chars[s..e].iter().map(|c| c.ch).collect())
            .collect();
        let joined = lines.join("|");
        let expected = "持ってきてないし|もうかけてくる|でも大丈夫";
        assert_eq!(joined, expected);
    }

    #[test]
    fn budoux_folds_overlong_sentence_at_natural_pause_and_protects_compounds() {
        let words = vec![
            wt("お父さんにバレたらお母さんだって", 0.0, 2.0),
            wt("怒られるんだから", 2.0, 3.0),
            wt("で", 3.75, 3.85),
            wt("も", 3.85, 3.95),
            wt("さお父さんってホント厳しいよね。", 3.95, 5.5),
        ];
        let chars = build_char_timings(&words);
        let mut text = String::new();
        let mut end_bytes = Vec::new();
        for c in &chars {
            text.push(c.ch);
            end_bytes.push(text.len());
        }
        let probs = HashMap::new();
        let tuning = TuningConfig::default();
        let ranges = segment_chunk_with_probs(&chars, &end_bytes, &probs, &tuning, 24);
        let lines: Vec<String> = ranges
            .iter()
            .map(|&(s, e)| chars[s..e].iter().map(|c| c.ch).collect())
            .collect();
        let exp0 = "お父さんにバレたらお母さんだって怒られるんだから";
        let exp1 = "でもさお父さんってホント厳しいよね。";
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0], exp0);
        assert_eq!(lines[1], exp1);
    }

    #[test]
    fn collapse_ja_filler_runs_collapses_asr_phrase_loops() {
        let loop1 = "うんああうんああうんああうんああうんああ";
        let out1 = collapse_ja_filler_runs_text(loop1);
        assert_eq!(out1, "うんああうんああ");

        let loop2 = "気持ちいい気持ちいい気持ちいい気持ちいい";
        let out2 = collapse_ja_filler_runs_text(loop2);
        assert_eq!(out2, "気持ちいい気持ちいい");

        // Normal 2x Japanese reduplication must stay intact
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
}
