use std::collections::HashSet;
use lisudoku_solver::{solver::logical::techniques::TechniqueKind, types::{CellPosition, SolutionStep}};
use lisudoku_ocr::CellCandidates;
use crate::LISUDOKU_BASE_URL;

#[allow(unused)]
pub fn compute_steps_text(steps: Vec<SolutionStep>, candidates: Vec<CellCandidates>) -> String {
  let relevant_steps: Vec<SolutionStep> = filter_relevant_steps(steps, candidates);
  if relevant_steps.len() == 1 {
    return format!("There is a {}  \n\n", step_description(&relevant_steps[0]))
  }

  let mut text = String::default();
  text += "Steps to make progress  \n";
  for (index, step) in relevant_steps.iter().enumerate() {
    text += "* ";
    if index == relevant_steps.len() - 1 {
      text += "Finally, there is a ";
    }
    text += &format!("{}  \n", step_description(&step));
  }
  text += "\n";
  text
}

fn filter_relevant_steps(steps: Vec<SolutionStep>, candidates_list: Vec<CellCandidates>) -> Vec<SolutionStep> {
  let mut candidates = vec![ vec![ HashSet::new(); 9 ]; 9 ];
  for CellCandidates { cell, values } in candidates_list {
    candidates[cell.row][cell.col] = values.iter().cloned().collect();
  }
  steps.into_iter().filter(|step| !is_redundant_step(step, &candidates)).collect()
}

fn is_redundant_step(step: &SolutionStep, candidates: &Vec<Vec<HashSet<u32>>>) -> bool {
  match step.technique_kind {
    TechniqueKind::CandidateInitialization => true,
    TechniqueKind::HiddenSingle | TechniqueKind::NakedSingle | TechniqueKind::ThermoNakedSingle => false,
    TechniqueKind::HiddenPair | TechniqueKind::HiddenTriple => {
      cells_only_contain_candidates(&step.cells, &step.values, candidates)
    },
    TechniqueKind::XYWing => {
      let z_value = step.values[2];
      cells_do_not_contain_candidates(&step.affected_cells, &vec![ z_value ], candidates)
    },
    TechniqueKind::KropkiCommonPeerElimination => {
      cells_do_not_contain_set(&step.affected_cells, &step.values, candidates)
    },
    TechniqueKind::XWing | TechniqueKind::ThermoCandidateUpdate | TechniqueKind::KillerCandidateUpdate |
      TechniqueKind::Killer45 | TechniqueKind::KropkiPairCandidateUpdate | TechniqueKind::KropkiChainCandidateUpdate | TechniqueKind::TopBottomCandidateUpdate |
      TechniqueKind::CommonPeerElimination | TechniqueKind::TurbotFish |
      TechniqueKind::NakedPair | TechniqueKind::NakedTriple |
      TechniqueKind::LockedCandidatePair | TechniqueKind::LockedCandidateTriple | TechniqueKind::EmptyRectangle => {
        cells_do_not_contain_candidates(&step.affected_cells, &step.values, candidates)
    },
    // TODO: should probably improve these
    TechniqueKind::AdhocNakedSet | TechniqueKind::ArrowCandidateUpdate | TechniqueKind::RenbanCandidateUpdate |
      TechniqueKind::PalindromeValue | TechniqueKind::PalindromeCandidateUpdate | TechniqueKind::ArrowAdvancedCandidateUpdate |
      TechniqueKind::KropkiAdvancedCandidateUpdate | TechniqueKind::ArrowCommonPeerElimination |
      TechniqueKind::NishioForcingChain => false,
  }
}

fn cells_only_contain_candidates(cells: &Vec<CellPosition>, values: &Vec<u32>, candidates: &Vec<Vec<HashSet<u32>>>) -> bool {
  cells.iter().all(|&CellPosition { row, col }| {
    !candidates[row][col].is_empty() && candidates[row][col].difference(&values.iter().cloned().collect()).cloned().collect::<HashSet<u32>>().is_empty()
  })
}

fn cells_do_not_contain_candidates(cells: &Vec<CellPosition>, values: &Vec<u32>, candidates: &Vec<Vec<HashSet<u32>>>) -> bool {
  cells.iter().all(|&CellPosition { row, col }| {
    !candidates[row][col].is_empty() && candidates[row][col].intersection(&values.iter().cloned().collect()).cloned().collect::<HashSet<u32>>().is_empty()
  })
}

fn cells_do_not_contain_set(cells: &Vec<CellPosition>, values: &Vec<u32>, candidates: &Vec<Vec<HashSet<u32>>>) -> bool {
  cells.iter().enumerate().all(|(index, &CellPosition { row, col })| {
    !candidates[row][col].is_empty() && !candidates[row][col].contains(&values[index])
  })
}

fn step_description(step: &SolutionStep) -> String {
  String::from(
    format!(
      "[{}]({}) {}",
      technique_kind_display(step.technique_kind), technique_kind_url(step.technique_kind), step_details(step)
    )
  )
}

fn step_details(step: &SolutionStep) -> String {
  let cell_displays: Vec<String> = step.cells.iter().map(|cell| cell.to_string()).collect();
  let cells = cell_displays.join(", ");
  let affected_cells = step.affected_cells.iter().map(|cell| cell.to_string()).collect::<Vec<String>>().join(", ");
  let area_displays: Vec<String> = step.areas.iter().map(|area| area.to_string()).collect();
  let mut sorted_values = step.values.to_vec();
  sorted_values.sort();
  let values = sorted_values.iter().map(|val| val.to_string()).collect::<Vec<String>>().join(", ");

  match step.technique_kind {
    TechniqueKind::HiddenSingle => {
      format!(">!{}!< in >!{}!< on cell >!{}!<", step.values[0], step.areas[0].to_string(), step.cells[0].to_string())
    },
    TechniqueKind::NakedSingle => {
      format!(">!{}!< on cell >!{}!<", step.values[0], step.cells[0].to_string())
    },
    TechniqueKind::HiddenPair | TechniqueKind::HiddenTriple => {
      format!("of >!{}!< in >!{}!<", values, step.areas[0].to_string())
    },
    TechniqueKind::XWing => {
      format!(
        " on cells >!{} ({} and {})!< removes >!{} from {} ({} and {})!<",
        cells, area_displays[0], area_displays[1], values, affected_cells,
        area_displays[2], area_displays[3]
      )
    },
    TechniqueKind::XYWing => {
      let z_value = step.values[2];
      format!(
        "of >!{}!< with pivot at >!{}!< and pincers at >!{} and {}!< which removes >!{}!< from >!{}!<",
        values, cell_displays[0], cell_displays[1], cell_displays[2], z_value, affected_cells
      )
    },
    TechniqueKind::CommonPeerElimination => {
      format!(
        " to remove value >!{}!< from >!{}<! because it would eliminate it as candidate from >!{} (cells {})!<",
        values, affected_cells, step.areas[0].to_string(), cells
      )
    },
    TechniqueKind::TurbotFish => {
      format!(
        " on strong links >!{}-{}!< and >!{}-{}!<. Because >!{} and {}!< see each other, at least one \
        of >!{} and {}!< will be >!{}!<, so remove >!{} from cells {}!<",
        cell_displays[0], cell_displays[1], cell_displays[2], cell_displays[3],
        cell_displays[0], cell_displays[2], cell_displays[1], cell_displays[3],
        values, values, affected_cells
      )
    },
    TechniqueKind::NakedPair | TechniqueKind::NakedTriple => {
      format!(
        "of >!{}!< in >!{}!< removes >!{} from {}!<",
        values, step.areas[0].to_string(), values, affected_cells,
      )
    },
    TechniqueKind::LockedCandidatePair | TechniqueKind::LockedCandidateTriple => {
      format!(
        ">!({})!< >!{} in {}!< removes >!{}!< from >!{}!<",
        values, step.areas[0].to_string(), step.areas[1].to_string(), values, affected_cells,
      )
    },
    TechniqueKind::EmptyRectangle => {
      format!(
        "in >!{}!< that sees strong link >!{}-{}!< to remove >!{}!< from >!{}!<",
        step.areas[0].to_string(), cell_displays[0], cell_displays[1], values, affected_cells
      )
    },
    TechniqueKind::CandidateInitialization | TechniqueKind::ThermoNakedSingle | TechniqueKind::ThermoCandidateUpdate | TechniqueKind::KillerCandidateUpdate |
      TechniqueKind::Killer45 | TechniqueKind::KropkiPairCandidateUpdate | TechniqueKind::KropkiChainCandidateUpdate | TechniqueKind::TopBottomCandidateUpdate |
      TechniqueKind::KropkiCommonPeerElimination => unimplemented!(),
    TechniqueKind::AdhocNakedSet | TechniqueKind::ArrowCandidateUpdate | TechniqueKind::RenbanCandidateUpdate |
      TechniqueKind::PalindromeValue | TechniqueKind::PalindromeCandidateUpdate | TechniqueKind::ArrowAdvancedCandidateUpdate |
      TechniqueKind::KropkiAdvancedCandidateUpdate | TechniqueKind::ArrowCommonPeerElimination |
      TechniqueKind::NishioForcingChain => unimplemented!(),
  }
}

fn technique_kind_display(technique_kind: TechniqueKind) -> String {
  let s = match technique_kind {
    TechniqueKind::NakedSingle => "Naked Single",
    TechniqueKind::HiddenSingle => "Hidden Single",
    TechniqueKind::LockedCandidatePair => "Box-Line Reduction",
    TechniqueKind::NakedPair => "Naked Pair",
    TechniqueKind::HiddenPair => "Hidden Pair",
    TechniqueKind::CommonPeerElimination => "Common Peer Elimination",
    TechniqueKind::LockedCandidateTriple => "Box-Line Reduction",
    TechniqueKind::NakedTriple => "Naked Triple",
    TechniqueKind::HiddenTriple => "Hidden Triple",
    TechniqueKind::XWing => "X-Wing",
    TechniqueKind::XYWing => "XY-Wing",
    TechniqueKind::TurbotFish => "Turbot Fish",
    TechniqueKind::EmptyRectangle => "Empty Rectangle",
    TechniqueKind::CandidateInitialization | TechniqueKind::ThermoNakedSingle | TechniqueKind::ThermoCandidateUpdate | TechniqueKind::KillerCandidateUpdate | TechniqueKind::Killer45 | TechniqueKind::KropkiPairCandidateUpdate |
      TechniqueKind::KropkiChainCandidateUpdate | TechniqueKind::TopBottomCandidateUpdate |
      TechniqueKind::KropkiCommonPeerElimination => unimplemented!(),
    TechniqueKind::AdhocNakedSet | TechniqueKind::ArrowCandidateUpdate | TechniqueKind::RenbanCandidateUpdate |
      TechniqueKind::PalindromeValue | TechniqueKind::PalindromeCandidateUpdate | TechniqueKind::ArrowAdvancedCandidateUpdate |
      TechniqueKind::KropkiAdvancedCandidateUpdate | TechniqueKind::ArrowCommonPeerElimination |
      TechniqueKind::NishioForcingChain => unimplemented!(),
  };
  String::from(s)
}

fn technique_kind_url(technique_kind: TechniqueKind) -> String {
  let url = match technique_kind {
    TechniqueKind::NakedSingle => "https://hodoku.sourceforge.net/en/tech_singles.php#n1",
    TechniqueKind::HiddenSingle => "https://hodoku.sourceforge.net/en/tech_singles.php#h1",
    TechniqueKind::LockedCandidatePair => "https://hodoku.sourceforge.net/en/tech_intersections.php",
    TechniqueKind::NakedPair => "https://hodoku.sourceforge.net/en/tech_naked.php#n2",
    TechniqueKind::HiddenPair => "https://hodoku.sourceforge.net/en/tech_hidden.php#h2",
    TechniqueKind::CommonPeerElimination => &format!("{}/learn#CommonPeerElimination", LISUDOKU_BASE_URL),
    TechniqueKind::LockedCandidateTriple => "https://hodoku.sourceforge.net/en/tech_intersections.php",
    TechniqueKind::NakedTriple => "https://hodoku.sourceforge.net/en/tech_naked.php#n3",
    TechniqueKind::HiddenTriple => "https://hodoku.sourceforge.net/en/tech_hidden.php#h3",
    TechniqueKind::XWing => "https://hodoku.sourceforge.net/en/tech_fishb.php#bf2",
    TechniqueKind::XYWing => "https://hodoku.sourceforge.net/en/tech_wings.php#xy",
    TechniqueKind::TurbotFish => "https://hodoku.sourceforge.net/en/tech_sdp.php#tf",
    TechniqueKind::EmptyRectangle => "https://hodoku.sourceforge.net/en/tech_sdp.php#er",
    TechniqueKind::CandidateInitialization | TechniqueKind::ThermoNakedSingle | TechniqueKind::ThermoCandidateUpdate | TechniqueKind::KillerCandidateUpdate | TechniqueKind::Killer45 | TechniqueKind::KropkiPairCandidateUpdate |
      TechniqueKind::KropkiChainCandidateUpdate | TechniqueKind::TopBottomCandidateUpdate |
      TechniqueKind::KropkiCommonPeerElimination => unimplemented!(),
    TechniqueKind::AdhocNakedSet | TechniqueKind::ArrowCandidateUpdate | TechniqueKind::RenbanCandidateUpdate |
      TechniqueKind::PalindromeValue | TechniqueKind::PalindromeCandidateUpdate | TechniqueKind::ArrowAdvancedCandidateUpdate |
      TechniqueKind::KropkiAdvancedCandidateUpdate | TechniqueKind::ArrowCommonPeerElimination |
      TechniqueKind::NishioForcingChain => unimplemented!(),
  };
  String::from(url)
}
