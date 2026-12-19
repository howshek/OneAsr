use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

const BUDOUX_JA_MODEL_JSON: &str = include_str!("budoux_ja.json");

struct BudouxModel {
    uw1: HashMap<String, i64>,
    uw2: HashMap<String, i64>,
    uw3: HashMap<String, i64>,
    uw4: HashMap<String, i64>,
    uw5: HashMap<String, i64>,
    uw6: HashMap<String, i64>,
    bw1: HashMap<String, i64>,
    bw2: HashMap<String, i64>,
    bw3: HashMap<String, i64>,
    tw1: HashMap<String, i64>,
    tw2: HashMap<String, i64>,
    tw3: HashMap<String, i64>,
    tw4: HashMap<String, i64>,
    total_score: i64,
}

impl BudouxModel {
    fn load_ja() -> Self {
        let mut raw: HashMap<String, HashMap<String, i64>> =
            serde_json::from_str(BUDOUX_JA_MODEL_JSON).expect("embedded budoux_ja.json is valid");
        let total_score: i64 = raw.values().flat_map(|g| g.values()).copied().sum();
        let mut take = |key: &str| raw.remove(key).unwrap_or_default();
        Self {
            uw1: take("UW1"),
            uw2: take("UW2"),
            uw3: take("UW3"),
            uw4: take("UW4"),
            uw5: take("UW5"),
            uw6: take("UW6"),
            bw1: take("BW1"),
            bw2: take("BW2"),
            bw3: take("BW3"),
            tw1: take("TW1"),
            tw2: take("TW2"),
            tw3: take("TW3"),
            tw4: take("TW4"),
            total_score,
        }
    }

    #[inline]
    fn weight(map: &HashMap<String, i64>, key: &str) -> i64 {
        map.get(key).copied().unwrap_or(0)
    }

    fn boundary_byte_offsets(&self, text: &str) -> HashSet<usize> {
        let mut out = HashSet::new();
        if text.is_empty() {
            return out;
        }
        out.insert(text.len());

        let mut offsets: Vec<usize> = text.char_indices().map(|(idx, _)| idx).collect();
        let n = offsets.len();
        if n < 2 {
            return out;
        }
        offsets.push(text.len());

        for i in 1..n {
            let mut score = -self.total_score;
            if i > 2 {
                score += 2 * Self::weight(&self.uw1, &text[offsets[i - 3]..offsets[i - 2]]);
                score += 2 * Self::weight(&self.tw1, &text[offsets[i - 3]..offsets[i]]);
            }
            if i > 1 {
                score += 2 * Self::weight(&self.uw2, &text[offsets[i - 2]..offsets[i - 1]]);
                score += 2 * Self::weight(&self.bw1, &text[offsets[i - 2]..offsets[i]]);
                score += 2 * Self::weight(&self.tw2, &text[offsets[i - 2]..offsets[i + 1]]);
            }
            score += 2 * Self::weight(&self.uw3, &text[offsets[i - 1]..offsets[i]]);
            score += 2 * Self::weight(&self.uw4, &text[offsets[i]..offsets[i + 1]]);
            score += 2 * Self::weight(&self.bw2, &text[offsets[i - 1]..offsets[i + 1]]);
            if i + 1 < n {
                score += 2 * Self::weight(&self.uw5, &text[offsets[i + 1]..offsets[i + 2]]);
                score += 2 * Self::weight(&self.bw3, &text[offsets[i]..offsets[i + 2]]);
                score += 2 * Self::weight(&self.tw3, &text[offsets[i - 1]..offsets[i + 2]]);
            }
            if i + 2 < n {
                score += 2 * Self::weight(&self.uw6, &text[offsets[i + 2]..offsets[i + 3]]);
                score += 2 * Self::weight(&self.tw4, &text[offsets[i]..offsets[i + 3]]);
            }

            if score > 0 {
                out.insert(offsets[i]);
            }
        }
        out
    }
}

fn ja_model() -> &'static BudouxModel {
    static MODEL: OnceLock<BudouxModel> = OnceLock::new();
    MODEL.get_or_init(BudouxModel::load_ja)
}

pub(super) fn ja_boundaries(text: &str) -> HashSet<usize> {
    ja_model().boundary_byte_offsets(text)
}

fn contains_ja_script(text: &str) -> bool {
    text.chars().any(|c| {
        matches!(
            c as u32,
            0x3040..=0x30FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF
        )
    })
}

pub(super) fn is_ja_budoux_glued(left: &str, right: &str) -> bool {
    let l = left.trim();
    let r = right.trim();
    if l.is_empty() || r.is_empty() {
        return false;
    }
    if !contains_ja_script(l) || !contains_ja_script(r) {
        return false;
    }
    let joined = format!("{l}{r}");
    !ja_boundaries(&joined).contains(&l.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ja_model_loads_and_glues_common_bunsetsu() {
        assert!(is_ja_budoux_glued("お", "母さん"));
        assert!(is_ja_budoux_glued("自分でした", "んじゃないの？"));
        assert!(is_ja_budoux_glued("行っ", "ちゃう"));
    }

    #[test]
    fn ja_model_splits_between_clauses() {
        let text = "今日はいい天気ですね。";
        let bounds = ja_boundaries(text);
        let kyou_wa = "今日は".len();
        assert!(
            bounds.contains(&kyou_wa),
            "expected BudouX boundary after 今日は in {text:?}: {bounds:?}"
        );
    }
}
