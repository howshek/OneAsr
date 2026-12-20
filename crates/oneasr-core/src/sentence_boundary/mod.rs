use crate::settings::TuningConfig;
use crate::subtitle::beautify::beautify_words_for_subtitle;
use crate::subtitle::text_rules::has_break_terminal_punctuation;
use serde::{Deserialize, Serialize};

mod assembly;
mod boundary_rules;
mod budoux;
mod digit_glue;
mod line_break;
mod preset;
mod profile;
mod punkt_map;
mod sat;
mod semantic;
mod simple_ja;
mod subtitle_layout;
#[cfg(test)]
mod tests;
mod types;
mod util;
mod vad_align;
mod watchability_merge;

use assembly::{
    LineSpan, build_boundaries_from_split_points, build_micro_chunks, build_sentences_from_lines,
    build_sentences_from_word_spans,
};
use preset::subtitle_length_preset_from_id;
use semantic::{build_split_points_from_hard_boundaries, split_points_to_spans};
use subtitle_layout::build_subtitle_layout_split_points;
use types::{SourceSentenceStep2, SplitReason};
use util::{from_core_words, to_core_words};
use watchability_merge::merge_watchability_spans_with;

pub use assembly::{source_sentences_to_srt, source_sentences_to_vtt};
pub(crate) use boundary_rules::{collapse_ja_filler_runs_text, is_ja_pure_filler};
pub(crate) use simple_ja::take_last_split_log;
pub use preset::{SubtitleLineBudget, subtitle_line_budget};
pub use types::{
    BoundaryDecisionKind, SentenceBoundaryRequest, SourceSentence,
    SourceSentenceStep2 as SourceSentences,
};

pub(crate) use util::{join_words, spacing_pieces};

pub use line_break::break_long_lines;
pub(crate) use util::is_no_space_script;

#[cfg(test)]
fn vad_gap_split_points(words: &[WordTokenDto]) -> Vec<(usize, SplitReason)> {
    vad_gap_split_points_with(words, &TuningConfig::default(), true)
}

/// 精修开时在词间大停顿处产生硬切点（切在左词之后）。
/// 在 `vad_refine_gap_split_sec` 到 `vad_gap_lexical_exempt_sec` 之间，
/// 若左右词触发日语词法绑定或行首助词（且非纯拟声词/句末标点），豁免硬切。
fn vad_gap_split_points_with(
    words: &[WordTokenDto],
    tuning: &TuningConfig,
    use_ja_spoken_rules: bool,
) -> Vec<(usize, SplitReason)> {
    let split_sec = tuning.vad_refine_gap_split_sec;
    let exempt_sec = tuning.vad_gap_lexical_exempt_sec;
    words
        .windows(2)
        .enumerate()
        .filter_map(|(i, pair)| {
            let gap = pair[1].start - pair[0].end;
            if gap <= split_sec {
                return None;
            }
            if exempt_sec > split_sec && gap <= exempt_sec {
                let prev = i
                    .checked_sub(1)
                    .and_then(|p| words.get(p))
                    .map(|w| w.word.as_str())
                    .unwrap_or("");
                let left = pair[0].word.as_str();
                let right = pair[1].word.as_str();
                let next2 = words.get(i + 2).map(|w| w.word.as_str()).unwrap_or("");
                let budoux_glued = tuning.use_budoux_ja
                    && (!use_ja_spoken_rules
                        || (!boundary_rules::is_japanese_spoken_end(prev, left, right, next2)
                            && !boundary_rules::is_ja_turn_start_after(left, right, next2)))
                    && budoux::is_ja_budoux_glued(left, right);
                let strict_bind = if use_ja_spoken_rules {
                    boundary_rules::is_japanese_lexical_bind(left, right)
                } else {
                    boundary_rules::is_japanese_strict_lexical_bind(left, right)
                };
                let split_starter_exempt = if use_ja_spoken_rules {
                    boundary_rules::is_split_hai(right, next2)
                } else {
                    boundary_rules::is_split_ja_starter(right, next2)
                };
                let lexical_bound = !has_break_terminal_punctuation(left)
                    && !boundary_rules::is_ja_pure_filler(left)
                    && !boundary_rules::is_ja_pure_filler(right)
                    && (budoux_glued
                        || strict_bind
                        || (boundary_rules::is_line_start_bound_particle(right)
                            && !split_starter_exempt));
                if lexical_bound {
                    return None;
                }
            }
            Some((i, SplitReason::VadGap))
        })
        .collect()
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct WordTokenDto {
    pub start: f64,
    pub end: f64,
    pub word: String,
}

impl WordTokenDto {
    pub(crate) fn untimed(word: impl Into<String>) -> Self {
        Self {
            start: f64::NAN,
            end: f64::NAN,
            word: word.into(),
        }
    }
}

fn normalize_for_grouping(request: &SentenceBoundaryRequest) -> Vec<WordTokenDto> {
    digit_glue::unglue_fused_ja_copula(digit_glue::glue_asr_split_digits(from_core_words(
        beautify_words_for_subtitle(to_core_words(request.words.clone())),
    )))
}

pub fn build_source_sentences_from_words(
    request: SentenceBoundaryRequest,
) -> Result<SourceSentenceStep2, String> {
    let default_tuning = TuningConfig {
        use_budoux_ja: false,
        use_sat: false,
        ..TuningConfig::default()
    };
    build_source_sentences_from_words_with_tuning(request, &default_tuning)
}

pub fn build_source_sentences_from_words_with_tuning(
    request: SentenceBoundaryRequest,
    tuning: &TuningConfig,
) -> Result<SourceSentenceStep2, String> {
    if request.words.is_empty() {
        return Err("words is empty".to_string());
    }

    let mut normalized_words = normalize_for_grouping(&request);
    if normalized_words.is_empty() {
        return Err("words is empty".to_string());
    }

    if crate::lang::to_lang_key(&request.source_lang) == "ja" && tuning.simple_neural_ja {
        return simple_ja::build_simple_neural_ja_sentences(request, normalized_words, tuning);
    }

    let vad_index = vad_align::SpeechSegmentIndex::new(request.vad_speech_segments.clone());
    let sat_active = sat::is_sat_available(tuning);
    let sat_pure_ja = sat_active && tuning.sat_pure_mode;
    let sat_ignore_punct = sat_pure_ja && tuning.sat_ignore_asr_punct;
    let profile = profile::profile_for_lang_with(
        &request.source_lang,
        tuning.use_budoux_ja,
        sat_pure_ja,
        sat_ignore_punct,
    );
    let preset = subtitle_length_preset_from_id(&request.subtitle_length_preset);

    let mut hard_split_points =
        build_split_points_from_hard_boundaries(&normalized_words[..], &*profile);
    if request.vad_refine {
        hard_split_points.extend(vad_gap_split_points_with(
            &normalized_words,
            tuning,
            profile.use_ja_spoken_rules(),
        ));
        hard_split_points.sort_by_key(|(index, _)| *index);
        hard_split_points.dedup_by_key(|(index, _)| *index);
    }
    if sat_active {
        let initial_spans = split_points_to_spans(normalized_words.len(), &hard_split_points);
        let limit = profile.source_limit(preset) as usize;
        let soft_max_chars = profile.is_char_based().then_some(limit);
        sat::apply_sat_splits(
            &mut normalized_words,
            &mut hard_split_points,
            &initial_spans,
            tuning,
            soft_max_chars,
        );
    }
    let micro_chunks = build_micro_chunks(&normalized_words, &vad_index);
    if micro_chunks.is_empty() {
        return Err("failed to build micro chunks".to_string());
    }
    let hard_indices: std::collections::HashSet<usize> =
        hard_split_points.iter().map(|(index, _)| *index).collect();
    let semantic_spans = split_points_to_spans(normalized_words.len(), &hard_split_points);
    let split_points = merge_split_points(
        hard_split_points.clone(),
        build_subtitle_layout_split_points(
            &normalized_words,
            &semantic_spans,
            &*profile,
            preset,
            &vad_index,
        ),
    );
    let spans = split_points_to_spans(normalized_words.len(), &split_points);
    if spans.is_empty() {
        return Err("failed to build sentence spans".to_string());
    }
    let spans = merge_watchability_spans_with(
        &normalized_words,
        &spans,
        &*profile,
        preset,
        &hard_indices,
        tuning,
    );
    let split_points = split_points_from_spans(&spans, &split_points, &hard_indices);

    let translation_sentences = build_sentences_from_word_spans(&normalized_words, &spans);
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
        words: normalized_words,
    })
}

pub fn build_sentences_from_transcript(
    request: SentenceBoundaryRequest,
    transcript_text: &str,
) -> Result<SourceSentenceStep2, String> {
    if request.words.is_empty() {
        return Err("words is empty".to_string());
    }
    let normalized_words = normalize_for_grouping(&request);
    if normalized_words.is_empty() {
        return Err("words is empty".to_string());
    }
    let vad_index = vad_align::SpeechSegmentIndex::new(request.vad_speech_segments.clone());
    let micro_chunks = build_micro_chunks(&normalized_words, &vad_index);
    if micro_chunks.is_empty() {
        return Err("failed to build micro chunks".to_string());
    }

    let spans = transcript_line_spans(&normalized_words, transcript_text);
    if spans.is_empty() {
        return Err("文稿的行和词对不上".to_string());
    }
    let translation_sentences = build_sentences_from_lines(&normalized_words, &spans);
    if translation_sentences.is_empty() {
        return Err("文稿的行和词对不上".to_string());
    }

    Ok(SourceSentenceStep2 {
        task_id: request.task_id,
        media_path: request.media_path,
        source_lang: request.source_lang,
        micro_chunk_total: micro_chunks.len(),

        boundary_total: 0,
        sentence_total: translation_sentences.len(),
        micro_chunks,
        boundaries: Vec::new(),
        translation_sentences,
        words: normalized_words,
    })
}

fn transcript_line_spans<'a>(words: &[WordTokenDto], text: &'a str) -> Vec<LineSpan<'a>> {
    let weight = |w: &str| w.chars().filter(|c| !c.is_whitespace()).count();
    let total: usize = words.iter().map(|word| weight(&word.word)).sum();
    let mut out: Vec<LineSpan<'a>> = Vec::new();
    let mut cursor = 0usize;
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let want = weight(line);
        if want == 0 {
            continue;
        }
        let first = cursor;
        cursor = (cursor + want).min(total);
        if cursor > first {
            out.push(LineSpan {
                first,
                last: cursor - 1,
                text: line,
            });
        }
    }
    if let Some(last) = out.last_mut()
        && cursor < total
    {
        last.last = total - 1;
    }
    out
}

fn merge_split_points(
    mut base: Vec<(usize, types::SplitReason)>,
    extra: Vec<(usize, types::SplitReason)>,
) -> Vec<(usize, types::SplitReason)> {
    base.extend(extra);
    base.sort_by_key(|(index, reason)| (*index, split_reason_priority(*reason)));
    base.dedup_by_key(|(index, _)| *index);
    base
}

fn split_reason_priority(reason: types::SplitReason) -> u8 {
    match reason {
        types::SplitReason::TerminalPunctuation => 1,
        types::SplitReason::VadGap => 1,
        types::SplitReason::SubtitleLayout => 2,
    }
}

fn split_points_from_spans(
    spans: &[(usize, usize)],
    original: &[(usize, types::SplitReason)],
    hard_indices: &std::collections::HashSet<usize>,
) -> Vec<(usize, types::SplitReason)> {
    if spans.len() < 2 {
        return Vec::new();
    }
    let mut original_by_end = std::collections::HashMap::<usize, types::SplitReason>::new();
    for (end, reason) in original.iter().copied() {
        original_by_end.entry(end).or_insert(reason);
    }
    spans
        .iter()
        .take(spans.len() - 1)
        .map(|(_, end)| {
            let reason = if hard_indices.contains(end) {
                types::SplitReason::TerminalPunctuation
            } else {
                original_by_end
                    .get(end)
                    .copied()
                    .unwrap_or(types::SplitReason::SubtitleLayout)
            };
            (*end, reason)
        })
        .collect()
}
