#!/usr/bin/env python3
"""Content-aware regression check for docs/math/MATH_INVENTORY.md.

The inventory's fourth column cites the live WuBuPreTrain equivalent for every
WIRED / PARTIAL WuBuMath export.  A bare ``file:line`` cannot be verified after
the surrounding file shifts, so every live reference is a ``path:symbol`` anchor:
the symbol must exist in the cited file as a call or definition, and the anchor
must be the exact verified live symbol recorded in EXPECTED_LIVE below.

Run: python3 tests/test_math_inventory_refs.py
"""
import json
import re
import unittest
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INV = ROOT / "docs" / "math" / "MATH_INVENTORY.md"

LIVE_REF = re.compile(r"([A-Za-z0-9_./-]+\.(?:c|h|cu)):([A-Za-z_][A-Za-z0-9_]*)")
NUMERIC_REF = re.compile(r"([A-Za-z0-9_./-]+\.(?:c|h|cu)):(\d+)")


def has_live_numeric_ref(text):
    for path, _line in NUMERIC_REF.findall(text):
        if "/" in path and "src/math/" not in path:
            return True
    return False

EXPECTED_LIVE = {
    'lorentz_to_poincare': {'src/wubu_sphere_layers.c:wubu_sphere_hyperboloid_to_poincare'},
    'manifold_lambda': {'src/wubu_riemann_opt.c:wubu_riem_conformal'},
    'manifold_riemannian_grad': {'src/wubu_riemann_opt.c:wubu_riem_riemannian_grad'},
    'poincare_distance': {'src/wubu_space.c:wubu_poincare_dist'},
    'poincare_exp': {'src/wubu_space.c:wubu_exp_map_x'},
    'poincare_log': {'src/wubu_space.c:wubu_log_map_x'},
    'poincare_to_lorentz': {'src/wubu_sphere_layers.c:wubu_sphere_poincare_to_hyperboloid'},
    'wubu_accuracy': {'src/wubu_model.c:wubu_eval_bytes_ex'},
    'wubu_bc_rotate': {'src/wubu_omni.c:omni_rgb_sample_bicubic'},
    'wubu_causal_apply': {'src/wubu_ball_attn.c:wubu_ball_attn_forward'},
    'wubu_causal_mask': {'src/wubu_ball_attn.c:wubu_ball_attn_forward'},
    'wubu_causal_respected': {'src/wubu_ball_attn.c:wubu_ball_attn_forward'},
    'wubu_cf_lorentz_dist': {'src/wubu_sphere_layers.c:wubu_sphere_hyperboloid_distance'},
    'wubu_cf_poincare_dist': {'src/wubu_space.c:wubu_poincare_dist'},
    'wubu_curvature_schedule': {'src/wubu_model.c:wubu_shell_curvature_objective'},
    'wubu_egrad2rgrad': {'src/wubu_riemann_opt.c:wubu_riem_riemannian_grad'},
    'wubu_einstein_midpoint': {'src/wubu_space.c:wubu_einstein_midpoint_poincare'},
    'wubu_ep_distance': {'tests/test_wubu_euclidparam.c:wubu_ep_distance'},
    'wubu_ep_from_ball': {'tests/test_wubu_euclidparam.c:wubu_ep_from_ball'},
    'wubu_ep_sgd_step': {'tests/test_wubu_euclidparam.c:wubu_ep_sgd_step'},
    'wubu_ep_to_ball': {'src/wubu_model.c:wubu_ep_row_fwd'},
    'wubu_expmap': {'src/wubu_space.c:wubu_exp_map_zero'},
    'wubu_expmap_scaled': {'src/wubu_space.c:wubu_exp_map_zero', 'src/wubu_space.c:wubu_log_map_zero'},
    'wubu_f1_score': {'src/wubu_model.c:wubu_eval_bytes_ex'},
    'wubu_fisher_diag': {'src/wubu_riemann_opt.c:wubu_riem_kfac_diag_scale'},
    'wubu_gyro_add': {'src/wubu_model.c:fast_mobius_add', 'src/wubu_space.c:wubu_mobius_add'},
    'wubu_gyro_norm': {'src/wubu_space.c:wubu_gyro_norm_clip'},
    'wubu_gyro_scalar_mul': {'src/wubu_space.c:wubu_exp_map_zero', 'src/wubu_space.c:wubu_log_map_zero'},
    'wubu_hattn_aggregate': {'src/wubu_ball_attn.c:wubu_ball_attn_forward'},
    'wubu_hattn_distance': {'src/wubu_ball_attn.c:wubu_ball_attn_forward'},
    'wubu_hattn_matching': {'src/wubu_ball_attn.c:wubu_ball_attn_forward'},
    'wubu_hc_clip': {'src/wubu_opt.c:wubu_hclip_tangent'},
    'wubu_hc_riemannian_norm': {'src/wubu_opt.c:wubu_hclip_tangent'},
    'wubu_hmha_forward': {'src/wubu_ball_attn.c:wubu_ball_attn_forward'},
    'wubu_hmlr_distance': {'src/wubu_model.c:wubu_geo_logits_fwd'},
    'wubu_hmlr_free': {'src/wubu_model.c:wubu_geo_logits_fwd'},
    'wubu_hmlr_init': {'src/wubu_model.c:wubu_geo_logits_fwd'},
    'wubu_hmlr_logits': {'src/wubu_model.c:wubu_geo_logits_fwd'},
    'wubu_hmlr_softmax': {'src/wubu_model.c:wubu_geo_logits_fwd'},
    'wubu_hmlr_train_step': {'src/wubu_model.c:wubu_geo_logits_fwd'},
    'wubu_hmoe_combine': {'src/wubu_main.c:wubu_ball_moe_forward'},
    'wubu_hmoe_load_balance': {'src/wubu_main.c:wubu_ball_moe_forward'},
    'wubu_hmoe_route': {'src/wubu_main.c:wubu_ball_moe_forward'},
    'wubu_hyperbolic_distance': {'src/wubu_space.c:wubu_poincare_dist'},
    'wubu_kfac_trace': {'src/wubu_riemann_opt.c:wubu_riem_kfac_diag_scale', 'src/wubu_riemann_opt.c:wubu_riem_kfac_factor_apply'},
    'wubu_kvc_append': {'src/wubu_kvfs.c:wubu_kvfs_append_token'},
    'wubu_kvc_decode': {'src/wubu_kvfs.c:wubu_kvfs_append_token'},
    'wubu_kvc_free': {'src/wubu_kvfs.c:wubu_kvfs_append_token'},
    'wubu_kvc_init': {'src/wubu_kvfs.c:wubu_kvfs_append_token'},
    'wubu_kvc_reset': {'src/wubu_kvfs.c:wubu_kvfs_append_token'},
    'wubu_lambda_factor': {'src/wubu_space.c:wubu_parallel_transport'},
    'wubu_logmap': {'src/wubu_space.c:wubu_log_map_zero'},
    'wubu_logmap_scaled': {'src/wubu_space.c:wubu_exp_map_zero', 'src/wubu_space.c:wubu_log_map_zero'},
    'wubu_lorentz_dist': {'src/wubu_sphere_layers.c:wubu_sphere_hyperboloid_distance'},
    'wubu_lorentz_grad_proj': {'src/wubu_riemann_opt.c:wubu_riem_clip_tangent'},
    'wubu_mobius_add': {'src/wubu_space.c:wubu_mobius_add'},
    'wubu_mobius_scalar': {'src/wubu_space.c:wubu_exp_map_zero', 'src/wubu_space.c:wubu_log_map_zero'},
    'wubu_natural_grad_step': {'src/wubu_riemann_opt.c:wubu_riem_adam_step'},
    'wubu_nested_scale': {'src/wubu_model.c:wubu_shell_curvature_init'},
    'wubu_parallel_transport': {'src/wubu_space.c:wubu_parallel_transport'},
    'wubu_parallel_transport_to_origin': {'src/wubu_space.c:wubu_parallel_transport'},
    'wubu_parallel_transport_to_p': {'src/wubu_space.c:wubu_parallel_transport'},
    'wubu_perplexity': {'src/wubu_model.c:wubu_eval_bytes_ex'},
    'wubu_poincare_clip': {'src/wubu_space.c:wubu_ball_project'},
    'wubu_poincare_dist': {'src/wubu_model.c:wubu_geo_logits_fwd', 'src/wubu_space.c:wubu_poincare_dist'},
    'wubu_poincare_exp': {'src/wubu_space.c:wubu_exp_map_x'},
    'wubu_poincare_exp_map': {'src/wubu_space.c:wubu_exp_map_zero'},
    'wubu_poincare_log': {'src/wubu_space.c:wubu_log_map_x'},
    'wubu_poincare_log_map': {'src/wubu_space.c:wubu_log_map_zero'},
    'wubu_positional_encode': {'src/wubu_model.c:rope_rotate_inplace'},
    'wubu_pv_add': {'src/wubu_sphere_layers.c:wubu_sphere_poincare_to_proper_velocity', 'src/wubu_sphere_layers.c:wubu_sphere_proper_velocity_to_poincare'},
    'wubu_radam_batch': {'src/wubu_riemann_opt.c:wubu_riem_adamw_rows_step'},
    'wubu_radam_free': {'src/wubu_riemann_opt.c:wubu_riem_adam_destroy'},
    'wubu_radam_init': {'src/wubu_riemann_opt.c:wubu_riem_adam_init'},
    'wubu_radam_step': {'src/wubu_riemann_opt.c:wubu_riem_adam_step'},
    'wubu_retract_sphere': {'src/wubu_space.c:wubu_ball_project', 'src/wubu_space.c:wubu_gyro_norm_clip'},
    'wubu_retract_stiefel': {'src/wubu_space.c:wubu_ball_project', 'src/wubu_space.c:wubu_gyro_norm_clip'},
    'wubu_rng_next': {'src/wubu_model.c:rng_next'},
    'wubu_rng_normal': {'src/wubu_model.c:rng_normal'},
    'wubu_rng_seed': {'src/wubu_model.c:wubu_splitmix64'},
    'wubu_rng_uniform': {'src/wubu_model.c:rng_uniform'},
    'wubu_rsgd_batch': {'src/wubu_riemann_opt.c:wubu_riem_adamw_rows_step'},
    'wubu_rsgd_step': {'src/wubu_riemann_opt.c:wubu_riem_adam_step'},
    'wubu_sn_estimate': {'src/wubu_opt.c:wubu_spectral_norm_power_iter'},
    'wubu_sn_normalize': {'src/wubu_opt.c:wubu_spectral_norm_power_iter'},
    'wubu_sphere_exp': {'src/wubu_sphere_layers.c:wubu_sphere_poincare_to_hyperboloid'},
    'wubu_sphere_tangent_proj': {'src/wubu_sphere_layers.c:wubu_sphere_poincare_to_hyperboloid'},
}


def parse_rows(text):
    rows = []
    for line in text.splitlines():
        if not line.startswith("| `src/"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) < 6:
            continue
        rows.append({
            "source": cells[0].strip("`"),
            "function": cells[1].strip("` "),
            "live": cells[3],
            "status": cells[4].strip("* "),
        })
    return rows


def anchors_in(cell):
    return {"%s:%s" % (path, sym) for path, sym in LIVE_REF.findall(cell)}


def resolve_anchor(anchor, root=ROOT):
    path, symbol = anchor.split(":", 1)
    target = root / path
    if not target.is_file():
        return "missing file %s" % path
    text = target.read_text(errors="replace")
    if not re.search(r"\b" + re.escape(symbol) + r"\s*\(", text):
        return "%s has no call or definition of %s" % (path, symbol)
    return None


@lru_cache(maxsize=None)
def symbol_occurrences(symbol, root=ROOT):
    count = 0
    pattern = re.compile(r"\b" + re.escape(symbol) + r"\s*\(")
    for base in ("src", "include"):
        for path in (root / base).rglob("*"):
            if path.suffix in (".c", ".h", ".cu"):
                count += len(pattern.findall(path.read_text(errors="replace")))
    return count


class MathInventoryRefsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = INV.read_text()
        cls.rows = parse_rows(cls.text)

    def test_inventory_has_expected_shape(self):
        self.assertEqual(len(self.rows), 510)

    def test_no_stale_numeric_refs_in_live_column(self):
        for row in self.rows:
            self.assertFalse(has_live_numeric_ref(row["live"]),
                             "stale numeric live ref in %s" % row["source"])

    def test_every_wired_partial_row_has_symbol_anchor(self):
        for row in self.rows:
            if row["status"] in ("WIRED", "PARTIAL"):
                self.assertTrue(anchors_in(row["live"]),
                                "no symbol anchor for %s" % row["function"])

    def test_anchor_symbol_resolves_and_matches_construct(self):
        for row in self.rows:
            if row["status"] not in ("WIRED", "PARTIAL"):
                continue
            anchors = anchors_in(row["live"])
            expected = EXPECTED_LIVE.get(row["function"])
            self.assertIsNotNone(expected,
                                 "no verified live symbol recorded for %s" % row["function"])
            self.assertEqual(anchors, expected,
                             "live anchor mismatch for %s" % row["function"])
            for anchor in anchors:
                problem = resolve_anchor(anchor)
                self.assertIsNone(problem, "%s: %s" % (row["function"], problem))

    def test_wired_anchors_are_live_code_not_tests(self):
        for row in self.rows:
            if row["status"] != "WIRED":
                continue
            for anchor in anchors_in(row["live"]):
                path, symbol = anchor.split(":", 1)
                self.assertFalse(path.startswith("tests/"),
                                 "%s wired only to tests" % row["function"])
                self.assertGreaterEqual(symbol_occurrences(symbol), 2,
                                        "%s not referenced outside definition" % symbol)

    def test_present_unwired_rows_are_none(self):
        for row in self.rows:
            if row["status"] == "PRESENT-UNWIRED":
                self.assertEqual(row["live"], "none",
                                 "%s marked unwired but has live ref" % row["function"])

    def test_headline_counts_match_table(self):
        counts = {"WIRED": 0, "PARTIAL": 0, "PRESENT-UNWIRED": 0}
        for row in self.rows:
            self.assertIn(row["status"], counts)
            counts[row["status"]] += 1
        expected = ("WIRED: %d | PARTIAL: %d | PRESENT-UNWIRED: %d"
                    % (counts["WIRED"], counts["PARTIAL"], counts["PRESENT-UNWIRED"]))
        self.assertIn(expected, self.text)

    def test_missing_table_refs_resolve(self):
        missing_start = self.text.index("## Missing equation-level constructs")
        tail = self.text[missing_start:]
        anchors = anchors_in(tail)
        self.assertTrue(anchors)
        for anchor in anchors:
            problem = resolve_anchor(anchor)
            self.assertIsNone(problem, problem)

    def test_math_cards_live_refs_resolve(self):
        cards = json.loads((ROOT / "research" / "math_cards_math.json").read_text())
        for card in cards:
            for anchor in anchors_in(card.get("task", "")):
                problem = resolve_anchor(anchor)
                self.assertIsNone(problem, "%s: %s" % (card["id"], problem))
        nested = next(c for c in cards if c["id"] == "nested-ball-curvature-ladder")
        self.assertIn("wubu_bounded_curvature", nested["task"])
        self.assertFalse(has_live_numeric_ref(nested["task"]))

    def test_negative_control_rejects_wrong_construct(self):
        bad_rows = [
            {"source": "src/math/wubu_curvature.c:3", "function": "wubu_curvature_step",
             "live": "src/wubu_model.c:1910", "status": "WIRED"},
            {"source": "src/math/wubu_hyp_dist.c:4", "function": "wubu_poincare_dist",
             "live": "`src/wubu_model.c:8720`", "status": "WIRED"},
            {"source": "src/math/wubu_rng.c:4", "function": "wubu_rng_seed",
             "live": "`src/wubu_model.c:adamw_range_simd`", "status": "PARTIAL"},
        ]
        for row in bad_rows:
            if row["status"] in ("WIRED", "PARTIAL"):
                ok = False
                if not has_live_numeric_ref(row["live"]):
                    anchors = anchors_in(row["live"])
                    ok = (anchors == EXPECTED_LIVE.get(row["function"])
                          and all(resolve_anchor(a) is None for a in anchors))
                self.assertFalse(ok, "bad reference accepted: %r" % row)


if __name__ == "__main__":
    unittest.main()
