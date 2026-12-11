"""Natural-carrier minimal-pair benchmark and manifest utilities.

Every case uses a natural carrier phrase (never isolated OOD space-separated phones
like ``t a t``) with an explicit split (``train`` vs ``heldout``) so Part 1B rollout
distillation trains strictly on ``train`` carriers and evaluates generalization on
unseen ``heldout`` carriers and unseen speakers.
"""
from __future__ import annotations

import json
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class MinimalPairCase:
    case_id: str
    contrast: str          # es_rhotic | cs_r_caron | it_gemination | stop_voicing | vowel_quantity | non_target_control
    language: str
    split: str             # train | heldout
    pos_ipa: str           # requested target realization (e.g. Spanish trill)
    neg_ipa: str           # minimal-pair twin to contrast against (e.g. Spanish tap)
    pos_label: str         # human-readable label for pos
    neg_label: str         # human-readable label for neg
    relabel_ipa: str | None = None   # optional cross-language relabelling control (e.g. Italian geminate rː)
    context_cell: str = "default"    # per-context stratification cell (P4 protocol)
    acoustic_metric: str = "trill_modulation"  # trill_modulation | r_caron_centroid | stop_voicing | duration_ratio

    def normalized(self) -> "MinimalPairCase":
        return MinimalPairCase(
            case_id=self.case_id,
            contrast=self.contrast,
            language=self.language,
            split=self.split,
            pos_ipa=unicodedata.normalize("NFC", self.pos_ipa),
            neg_ipa=unicodedata.normalize("NFC", self.neg_ipa),
            pos_label=self.pos_label,
            neg_label=self.neg_label,
            relabel_ipa=unicodedata.normalize("NFC", self.relabel_ipa) if self.relabel_ipa else None,
            context_cell=self.context_cell,
            acoustic_metric=self.acoustic_metric,
        )

    def to_json(self) -> dict:
        return asdict(self)


DEFAULT_CASES: list[MinimalPairCase] = [
    # ---- Spanish alveolar trill vs tap (train carriers) ----
    MinimalPairCase(
        case_id="es_perro_kore",
        contrast="es_rhotic",
        language="es",
        split="train",
        pos_ipa="el ˈpero ˈkore ˈrapido",
        neg_ipa="el ˈpeɾo ˈkore ˈrapido",
        relabel_ipa="el pˈerːo ˈkore ˈrapido",
        pos_label="trill",
        neg_label="tap",
        context_cell="e_o",
        acoustic_metric="trill_modulation",
    ),
    MinimalPairCase(
        case_id="es_karo_nwebo",
        contrast="es_rhotic",
        language="es",
        split="train",
        pos_ipa="es un ˈkaro ˈnweβo",
        neg_ipa="es un ˈkaɾo ˈnweβo",
        relabel_ipa="es un kˈarːo ˈnweβo",
        pos_label="trill",
        neg_label="tap",
        context_cell="a_o",
        acoustic_metric="trill_modulation",
    ),
    MinimalPairCase(
        case_id="es_para_tarde",
        contrast="es_rhotic",
        language="es",
        split="train",
        pos_ipa="la ˈpara ˈtarde",
        neg_ipa="la ˈpaɾa ˈtarde",
        relabel_ipa="la pˈarːa ˈtarde",
        pos_label="trill",
        neg_label="tap",
        context_cell="a_a",
        acoustic_metric="trill_modulation",
    ),
    MinimalPairCase(
        case_id="es_moro_grande",
        contrast="es_rhotic",
        language="es",
        split="train",
        pos_ipa="el ˈmoro ˈɡrande",
        neg_ipa="el ˈmoɾo ˈɡrande",
        relabel_ipa="el mˈorːo ˈɡrande",
        pos_label="trill",
        neg_label="tap",
        context_cell="o_o",
        acoustic_metric="trill_modulation",
    ),
    # ---- Spanish alveolar trill vs tap (HELD-OUT carriers) ----
    MinimalPairCase(
        case_id="es_koro_lento_ho",
        contrast="es_rhotic",
        language="es",
        split="heldout",
        pos_ipa="ˈkoro ˈlento por la ˈkaje",
        neg_ipa="ˈkoɾo ˈlento por la ˈkaje",
        relabel_ipa="kˈorːo ˈlento por la ˈkaje",
        pos_label="trill",
        neg_label="tap",
        context_cell="o_o",
        acoustic_metric="trill_modulation",
    ),
    MinimalPairCase(
        case_id="es_sero_alto_ho",
        contrast="es_rhotic",
        language="es",
        split="heldout",
        pos_ipa="el ˈsero ˈalto ˈbrilja",
        neg_ipa="el ˈseɾo ˈalto ˈbrilja",
        relabel_ipa="el sˈerːo ˈalto ˈbrilja",
        pos_label="trill",
        neg_label="tap",
        context_cell="e_o",
        acoustic_metric="trill_modulation",
    ),
    MinimalPairCase(
        case_id="es_bara_larga_ho",
        contrast="es_rhotic",
        language="es",
        split="heldout",
        pos_ipa="una ˈbara ˈlarɣa de maˈdeɾa",
        neg_ipa="una ˈbaɾa ˈlarɣa de maˈdeɾa",
        relabel_ipa="una bˈarːa ˈlarɣa de maˈdeɾa",
        pos_label="trill",
        neg_label="tap",
        context_cell="a_a",
        acoustic_metric="trill_modulation",
    ),
    # ---- Czech raised trill ř vs r (P4-validated vowel contexts: /e/, /i/, /u/) ----
    MinimalPairCase(
        case_id="cs_reka_e",
        contrast="cs_r_caron",
        language="cs",
        split="train",
        pos_ipa="ta ˈr̝ɛka ˈtɛtʃɛ ˈpomalu",
        neg_ipa="ta ˈrɛka ˈtɛtʃɛ ˈpomalu",
        pos_label="r_caron",
        neg_label="r_plain",
        context_cell="before_e",
        acoustic_metric="r_caron_centroid",
    ),
    MinimalPairCase(
        case_id="cs_rikat_i",
        contrast="cs_r_caron",
        language="cs",
        split="train",
        pos_ipa="ˈmusiːm to ˈr̝iːkat ˈjasɲɛ",
        neg_ipa="ˈmusiːm to ˈriːkat ˈjasɲɛ",
        pos_label="r_caron",
        neg_label="r_plain",
        context_cell="before_i",
        acoustic_metric="r_caron_centroid",
    ),
    MinimalPairCase(
        case_id="cs_ruze_u_ho",
        contrast="cs_r_caron",
        language="cs",
        split="heldout",
        pos_ipa="ˈkrɑːsnaː ˈr̝uːʒɛ v ˈzahradiɛ",
        neg_ipa="ˈkrɑːsnaː ˈruːʒɛ v ˈzahradiɛ",
        pos_label="r_caron",
        neg_label="r_plain",
        context_cell="before_u",
        acoustic_metric="r_caron_centroid",
    ),
    MinimalPairCase(
        case_id="cs_more_e_ho",
        contrast="cs_r_caron",
        language="cs",
        split="heldout",
        pos_ipa="ˈʃirokɛː ˈmor̝ɛ jɛ ˈklidnɛː",
        neg_ipa="ˈʃirokɛː ˈmorɛ jɛ ˈklidnɛː",
        pos_label="r_caron",
        neg_label="r_plain",
        context_cell="before_e",
        acoustic_metric="r_caron_centroid",
    ),
    # ---- Italian singleton vs geminate (positive control contrast in guided regime) ----
    MinimalPairCase(
        case_id="it_fatto_fato",
        contrast="it_gemination",
        language="it",
        split="train",
        pos_ipa="ˈkwesto ˈfatːo ɛ ˈvero",
        neg_ipa="ˈkwesto ˈfato ɛ ˈvero",
        pos_label="geminate",
        neg_label="singleton",
        context_cell="a_t_o",
        acoustic_metric="duration_ratio",
    ),
    MinimalPairCase(
        case_id="it_karra_kara_ho",
        contrast="it_gemination",
        language="it",
        split="heldout",
        pos_ipa="la ˈkarːa ˈpasa ˈlentamente",
        neg_ipa="la ˈkara ˈpasa ˈlentamente",
        pos_label="geminate",
        neg_label="singleton",
        context_cell="a_r_a",
        acoustic_metric="trill_modulation",
    ),
    # ---- Stop voicing in natural carriers (alveolar + velar) ----
    MinimalPairCase(
        case_id="it_dato_tato_ho",
        contrast="stop_voicing",
        language="it",
        split="heldout",
        pos_ipa="il ˈdato ˈnjɛnte ˈkambja",
        neg_ipa="il ˈtato ˈnjɛnte ˈkambja",
        pos_label="voiced_d",
        neg_label="voiceless_t",
        context_cell="alveolar",
        acoustic_metric="stop_voicing",
    ),
    MinimalPairCase(
        case_id="it_gala_kala_ho",
        contrast="stop_voicing",
        language="it",
        split="heldout",
        pos_ipa="la ˈɡala ˈsera ˈpjɛna",
        neg_ipa="la ˈkala ˈsera ˈpjɛna",
        pos_label="voiced_g",
        neg_label="voiceless_k",
        context_cell="velar",
        acoustic_metric="stop_voicing",
    ),
]


def load_cases(
    path: Path | None = None,
    contrasts: list[str] | None = None,
    splits: list[str] | None = None,
) -> list[MinimalPairCase]:
    """Load default or JSONL minimal-pair cases, filtered by contrast and split."""
    if path is None:
        cases = [c.normalized() for c in DEFAULT_CASES]
    else:
        cases = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            cases.append(MinimalPairCase(**json.loads(line)).normalized())
    if contrasts:
        allowed = set(contrasts)
        cases = [c for c in cases if c.contrast in allowed]
    if splits:
        allowed_s = set(splits)
        cases = [c for c in cases if c.split in allowed_s]
    if not cases:
        raise ValueError(f"no minimal-pair cases matched contrasts={contrasts!r} splits={splits!r}")
    return cases
