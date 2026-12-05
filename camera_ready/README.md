# Camera-ready analyses
These analyses recompute cross-language noun geometry after identifying a Bengali list offset. The original numerical results remain in the repository for provenance. [Alignment decision](ALIGNMENT.md) · [Hub model weights and signatures](https://huggingface.co/malharinamdar/indic-sae-universality).

From this repository's root, download the two Hub archives into a writable scratch directory. The original signatures are already in results/. Unzip analysis/analysis-supplement.zip into a folder (called supplement below) and analysis/fused-signatures.zip into fused/. Use the folder containing october/signatures as supplement. Install numpy and scipy for the following CPU commands.

    python camera_ready/calibrate.py --release results --extra supplement/october/signatures --out recomputed --bootstrap 2000
    python camera_ready/additional_checks.py . fused recomputed/additional-results.json
    python camera_ready/probe_only.py fused recomputed --draws 5000

calibrate.py reports the historical positional join, the conservative Bengali prefix (IDs <173), and a secondary salvage alignment that removes the extra Bengali word at source index 173 and shifts the available tail. Every mode preserves Hindi–Marathi. For the conservative 114-ID Marathi–Bengali composition control, the extra restriction is the historical Hindi eligibility intersection. RSA ranks the upper-triangular cosine similarities. M1 recenters inside each resample. The bootstrap samples nouns and paired random-model draws, removes duplicate-identity pairs and uses frequency-weighted midranks. The 95%, three- and ten-test intervals use percentile tails. The three-pair correction applies to the prespecified full-pair family within a measurement configuration. M1 was developed after the original analysis. Treat corrected analyses as post hoc.

additional_checks.py repeats the three one-sided floor A label shuffles and the all/last-subword raw floor checks. probe_only.py holds two direct-trained checkpoints and one random checkpoint per language fixed while switching direct/translated evaluation corpora. The four conditions use identical noun IDs and a shared bootstrap resample.

The historical October compute and CPU scripts are in october/. Their default analyses reproduce the historical ID convention with the original base code and archived signatures. The scripts document the archived pod layout; they do not provision a paid GPU. The Hub release contains layer-3 SAE weights for available runs, fused layer/pooling outputs and the three upstream 54M checkpoints converted to safetensors. See the model card for loading and provenance.

For the joint five-condition corpus/model substitution, rebuild the Gram matrices and rerun the paired 10,000-draw analysis on the corrected 94-ID set.

    python camera_ready/build_grams.py results supplement/october/signatures recomputed/joint
    python camera_ready/analyze_swaps.py --input recomputed/joint/common_grams.npz --draws 10000 --out recomputed/joint/swap-results.json

The default concept loader for fresh extraction now uses lexicons/noun_alignment.json. The original snapshot retains the historical positional loader. Alternate equal-length lists without a manifest keep the historical positional behavior. The manifest explicitly lists the source words used for each concept. To run the regression checks in an environment with the probe dependencies installed, run python camera_ready/check_alignment.py. Historical pod setup scripts assume the archived /workspace directory layout. The node-local archive code has been copied with the base repository URL updated and the PyTorch initialization comment corrected.

The corrected calibration, layer/scale sweep and lexical sensitivity are stored alongside the scripts. Run layer_scale.py with the fused directory and an output JSON path. Run lexical_sensitivity.py with the base repository directory and an output JSON path; this lexical check also requires Transformers and the Sarvam-1 tokenizer. On the corrected Hindi–Bengali prefix the uncentered gap clears the three-test correction against both original random draws.
