# Cleanup manifest

Keep app, requirements.txt, config/resources.json and the approved research model for runtime. Keep the DDI index only where the terms permit. Docker excludes local datasets, models and caches by default and resolves approved artifacts outside the image.

The original ten models, source data, scripts, notebooks, and metrics support research and reproducibility. Keep the source data and model binaries local. Store dataset rights and hash information separately from any private Drive identifiers. Preserve the original baseline Git commit for reproducibility.

The inherited 1 directory is a local Python environment used to verify these results. The additional .venv scaffold and artifacts/deps were created during dependency setup. They are ignored. Restricted derivatives, source-only files and archive formats remain in their original locations to preserve manifest references. No existing resources were deleted or moved. The 1 directory can be archived once an equivalent environment is provisioned and tested, since moving it now would break platform-specific executable paths.

