# dataset/

Raw video files, stroke annotations, and dataset manifests live here.

## Structure (to be populated)

```
dataset/
├── manifest.json        ← dataset version registry
├── raw/                 ← raw .mp4 / .avi video files
├── annotations/         ← stroke boundary + label CSVs or JSONs
└── splits/              ← train / val / test split definitions
```

## Rules

- Every dataset version is immutable once created — never mutate a versioned entry
- All splits are defined in `manifest.json`, not computed ad-hoc
- Labels: `smash` | `controlled` (extensible, document any additions in manifest)
