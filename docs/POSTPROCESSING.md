# ROADINTEL post-processing and validation

ROADINTEL runs `U-Net probability -> binary mask -> repair -> skeleton -> geometry -> topology -> GeoJSON/GraphML`. The Flask app calls `road_extractor.pipeline.extract_roads`, the same entry point used by `scratch/phase4_audit.py`.

## Presets

`ExtractionConfig(postprocess_preset="conservative")` is the default. It keeps the current hysteresis/bridging behavior, does not enable ridge fusion, and does not remove scored edges.

| Preset | Hysteresis | Probability bridging | Edge filter | Ridge fusion |
|---|---|---|---|---|
| `conservative` | conservative | on | off | off |
| `balanced` | balanced | on | flag only | off |
| `high_recall` | high-recall | on | off | on |

Use `ExtractionConfig.legacy()` to restore the pre-optional behavior: hysteresis off, probability bridging off, ridge fusion off, and edge filtering off. The default remains conservative because no ground-truth masks are currently available; high-recall/ridge behavior has visible field, tree-line, and building false positives.

## Configuration reference

| Parameter | Default | Meaning |
|---|---:|---|
| `postprocess_preset` | `conservative` | Named behavior preset. |
| `threshold` | `0.38` | Single probability threshold when hysteresis is off. |
| `use_hysteresis` | `True` | Grow lower-confidence pixels from strong seeds. |
| `hysteresis_low_threshold` / `hysteresis_high_threshold` | `0.22` / `0.45` | Custom hysteresis thresholds. |
| `hysteresis_preset` | `conservative` | `conservative`, `balanced`, or `high_recall` thresholds. |
| `max_grow_distance_px` | `20` | Maximum weak-pixel growth distance. |
| `min_seed_size_px` | `20` | Minimum strong seed size. |
| `min_seed_skeleton_length_px` | `12` | Minimum seed skeleton length. |
| `min_object_size` | `50` | Small mask component threshold. |
| `closing_radius` | `6` | Morphological closing radius. |
| `bridge_kernel_size` | `25` | Existing mask bridge kernel size. |
| `collinear_max_gap` | `120` | Maximum collinear geometry gap. |
| `collinear_max_angle` | `20` | Collinear bridge angle tolerance. |
| `use_score_based_component_filter` | `True` | Use confidence/shape-aware component filtering. |
| `component_confidence_threshold` | `0.50` | Component probability support threshold. |
| `component_neighbor_distance_px` | `25` | Neighbor support search radius. |
| `min_component_skeleton_length_px` | `18` | Minimum supported component skeleton length. |
| `thin_component_max_length_px` | `25` | Thin component length allowance. |
| `use_prob_bridging` | `True` | Enable probability-guided endpoint bridges. |
| `max_bridge_gap_px` | `40` | Maximum probability bridge gap. |
| `bridge_min_mean_prob` | `0.25` | Minimum mean probability along a bridge. |
| `bridge_max_path_ratio` | `1.30` | Maximum path/chord ratio. |
| `bridge_direction_min_alignment` | `0.10` | Minimum endpoint direction alignment. |
| `bridge_max_direction_opposition_deg` | `120` | Maximum opposing endpoint angle. |
| `bridge_min_endpoint_prob` | `0.20` | Minimum endpoint probability. |
| `border_margin_px` | `3` | Border endpoints treated as truncated. |
| `bridge_dilation_radius_px` | `1` | Accepted bridge line dilation. |
| `use_node_merge_cleanup` | `True` | Merge near-duplicate graph nodes. |
| `node_merge_distance_px` | `4` | Node merge radius. |
| `use_edge_cleanup` | `True` | Remove invalid/duplicate graph edges. |
| `use_endpoint_snapping` | `False` | Optional dangling endpoint snapping. |
| `endpoint_snap_distance_px` | `3` | Endpoint snap radius. |
| `export_edge_scores` | `False` | Export additive edge score fields. |
| `use_cross_section_test` | `True` | Compute ridge-vs-step diagnostic score. |
| `cross_section_half_window_px` | `20` | Cross-section sampling half-window. |
| `cross_section_sample_offset_px` | `5` | First perpendicular sampling offset. |
| `edge_filter_mode` | `off` | `off`, `flag`, or reversible `remove`. |
| `min_edge_confidence` | `0.30` | Edge confidence removal/flag threshold. |
| `edge_confidence_prob_weight` | `0.45` | Probability contribution to confidence. |
| `edge_confidence_ridge_weight` | `0.30` | Cross-section ridge contribution. |
| `edge_confidence_building_penalty` | `0.15` | Building-outline penalty. |
| `edge_confidence_railway_penalty` | `0.10` | Railway-likeness penalty. |
| `railway_min_length_px` | `100` | Minimum railway-like edge length. |
| `railway_min_straightness` | `0.95` | Railway-like straightness threshold. |
| `railway_max_width_std` | `2.5` | Railway-like width variation threshold. |
| `use_ridge_fusion` | `False` | Experimental classical ridge recovery. |
| `ridge_sigmas` | `(2,3,4)` | Sato ridge scales. |
| `ridge_min_response` | `0.08` | Ridge response threshold. |
| `ridge_bright_on_dark` / `ridge_dark_on_bright` | `True` / `True` | Ridge polarity switches. |
| `ridge_min_prob` | `0.15` | Minimum U-Net probability on ridge pixels. |
| `ridge_min_prob_fraction` | `0.70` | Fraction of curve needing U-Net support. |
| `ridge_min_length_px` | `30` | Minimum accepted ridge length. |
| `ridge_min_continuity` | `0.70` | Fraction of ridge samples above response threshold. |
| `gsd_m_per_px` | `None` | Optional ground sampling distance. |
| `georef_bounds` / `georef_crs` | `None` | Optional geographic bounds and CRS. |

## Network confidence control

When the Flask analysis path creates outputs, it sets `export_edge_scores=True`. GeoJSON receives additive properties such as `road_confidence`, `is_bridge`, `low_class_confidence`, and `edge_source`; existing properties remain unchanged. The Network view slider filters lines in the browser only. It does not rerun the model or alter the stored graph. Bridges use magenta dashed styling, low-class-confidence edges use orange dotted styling, and flagged edges use red dashed styling.

Generated layer requests use `Cache-Control: no-store` and a job-version query string so the UI reads fresh output files.

## Audit commands

From the repository root:

```powershell
$env:PYTHONPATH="."
python scratch\phase4_audit.py --baseline
python scratch\phase4_audit.py --edge-scores
python scratch\phase4_audit.py --false-positive
python scratch\phase4_audit.py --ridge-fusion
python scratch\phase4_audit.py --final-ablation
python scratch\phase4_audit.py --baseline --set hard
```

The final ablation is written to `scratch/final_ablation/`. Ground-truth precision, recall, and F1 are reported as `n/a` unless matching masks exist under `scratch/gt/`.

## Known limitations

- Railway-like structures can resemble exceptionally straight roads; the system flags them but does not automatically delete them by default.
- Dense towns create building-edge and rooftop responses that require higher-resolution evidence or labels.
- Pale dirt roads may be missed by U-Net and ridge recovery can add field borders/tree lines.
- All pixel thresholds are resolution-dependent.
- Plain JPEGs without georeferencing remain in pixel coordinates.
- Ridge recovery is experimental and remains disabled by default until labeled validation demonstrates a net F1 gain.
