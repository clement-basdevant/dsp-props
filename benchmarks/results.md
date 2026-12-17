# Generated results

Written by `python benchmarks/make_results.py` from the result files of the benchmark
scripts; do not edit. A number quoted in the documentation is marked
`<!-- r:KEY -->value<!-- /r -->` and checked against this table in CI.

| Key | Value | Source |
| --- | --- | --- |
| `mutants.total` | 31 | `mutant_results.json` |
| `mutants.killed` | 31 | `mutant_results.json` |
| `mutants.examples` | 200 | `mutant_results.json` |
| `mutants.small_counterexamples` | 26 | `mutant_results.json` |
| `mutants.with_counterexample` | 30 | `mutant_results.json` |
| `mutants.counterexample_median` | 2 | `mutant_results.json` |
| `mutants.fail_within_3` | 26 | `mutant_results.json` |
| `precision.examples` | 200 | `precision_mutants.json` |
| `precision.seeds` | 3 | `precision_mutants.json` |
| `precision.fft_twiddles.default` | 90 ε | `precision_mutants.json` |
| `precision.fft_twiddles.passes_up_to` | 21 ε | `precision_mutants.json` |
| `precision.iir_coefficients.default` | 7.1e5 ε | `precision_mutants.json` |
| `precision.iir_coefficients.passes_up_to` | 1.9e5 ε | `precision_mutants.json` |
| `precision.iir_arithmetic.default` | 3.0e6 ε | `precision_mutants.json` |
| `precision.iir_arithmetic.passes_up_to` | 6.9e5 ε | `precision_mutants.json` |
| `precision.resampler_taps.default` | never | `precision_mutants.json` |
| `precision.resampler_taps.passes_up_to` | 6.2e7 ε | `precision_mutants.json` |
| `precision.resampler_arithmetic.default` | 1.1e5 ε | `precision_mutants.json` |
| `precision.resampler_arithmetic.passes_up_to` | 6.7e3 ε | `precision_mutants.json` |
| `precision.streaming_state.default` | 7.1e3 ε | `precision_mutants.json` |
| `precision.streaming_state.passes_up_to` | 750 ε | `precision_mutants.json` |
| `precision.realistic.fft_radix2_recursive_twiddles.loss` | 19 ε | `precision_mutants.json` |
| `precision.realistic.fft_radix2_recursive_twiddles.caught` | 0/3 | `precision_mutants.json` |
| `precision.realistic.fft_radix2_single_twiddles.loss` | 2.5e8 ε | `precision_mutants.json` |
| `precision.realistic.fft_radix2_single_twiddles.caught` | 3/3 | `precision_mutants.json` |
| `precision.realistic.fft_naive_dft_unreduced.loss` | 805 ε | `precision_mutants.json` |
| `precision.realistic.fft_naive_dft_unreduced.caught` | 3/3 | `precision_mutants.json` |
| `precision.realistic.fft_goertzel.loss` | 1.4e4 ε | `precision_mutants.json` |
| `precision.realistic.fft_goertzel.caught` | 3/3 | `precision_mutants.json` |
| `precision.realistic.iir_single_coefficients.loss` | 7.1e9 ε | `precision_mutants.json` |
| `precision.realistic.iir_single_coefficients.caught` | 3/3 | `precision_mutants.json` |
| `precision.reference.numpy_fft.loss` | 2.0 ε | `precision_mutants.json` |
| `precision.reference.radix2_accurate_twiddles.loss` | 2.0 ε | `precision_mutants.json` |
| `precision.reference.dft_accurate_twiddles.loss` | 3.5 ε | `precision_mutants.json` |
| `oracles.fft_twiddles.default` | 90 ε | `precision_oracles.json` |
| `oracles.fft_twiddles.fixed` | never | `precision_oracles.json` |
| `oracles.fft_twiddles.calibrated` | 21 ε | `precision_oracles.json` |
| `oracles.fft_twiddles.differential` | 240 ε | `precision_oracles.json` |
| `oracles.iir_coefficients.default` | 7.1e5 ε | `precision_oracles.json` |
| `oracles.iir_coefficients.fixed` | never | `precision_oracles.json` |
| `oracles.iir_coefficients.calibrated` | 1.7e3 ε | `precision_oracles.json` |
| `oracles.iir_coefficients.differential` | 7.1e5 ε | `precision_oracles.json` |
| `oracles.iir_arithmetic.default` | 3.0e6 ε | `precision_oracles.json` |
| `oracles.iir_arithmetic.fixed` | never | `precision_oracles.json` |
| `oracles.iir_arithmetic.calibrated` | 2.9e3 ε | `precision_oracles.json` |
| `oracles.iir_arithmetic.differential` | 190 ε | `precision_oracles.json` |
| `oracles.resampler_taps.default` | never | `precision_oracles.json` |
| `oracles.resampler_taps.fixed` | never | `precision_oracles.json` |
| `oracles.resampler_taps.calibrated` | never | `precision_oracles.json` |
| `oracles.resampler_taps.differential` | 1.5e7 ε | `precision_oracles.json` |
| `oracles.resampler_arithmetic.default` | 1.1e5 ε | `precision_oracles.json` |
| `oracles.resampler_arithmetic.fixed` | never | `precision_oracles.json` |
| `oracles.resampler_arithmetic.calibrated` | 430 ε | `precision_oracles.json` |
| `oracles.resampler_arithmetic.differential` | 100 ε | `precision_oracles.json` |
| `oracles.streaming_state.default` | 7.1e3 ε | `precision_oracles.json` |
| `oracles.streaming_state.fixed` | never | `precision_oracles.json` |
| `oracles.streaming_state.calibrated` | 28 ε | `precision_oracles.json` |
| `oracles.streaming_state.differential` | 750 ε | `precision_oracles.json` |
| `oracles.false_alarms` | 0 | `precision_oracles.json` |
| `oracles.trusted.fft` | 2.2 ε | `precision_oracles.json` |
| `oracles.trusted.iir` | 27 ε | `precision_oracles.json` |
| `oracles.trusted.resampler` | 17 ε | `precision_oracles.json` |
| `oracles.trusted.streaming` | 2.0 ε | `precision_oracles.json` |
| `calibrated.other_implementations` | 14 | `calibrated_tolerance.json` |
| `calibrated.correct_without_alarm` | 13 | `calibrated_tolerance.json` |
| `calibrated.correct_alarms` | 0 | `calibrated_tolerance.json` |
| `calibrated.torch_fft` | 156 ε | `calibrated_tolerance.json` |
| `calibrated.torch_fft_seeds_failing` | 3/3 | `calibrated_tolerance.json` |
| `calibrated.numpy_fft` | 2.7 ε | `calibrated_tolerance.json` |
| `calibrated.gain_min` | 7 | `calibrated_tolerance.json` |
| `calibrated.gain_max` | 3400 | `calibrated_tolerance.json` |
| `calibrated.filters` | 5 | `calibrated_tolerance.json` |
| `calibrated.ratios` | 4 | `calibrated_tolerance.json` |
| `validation.runs` | 2000 | `validation.json` |
| `validation.failed_runs` | 0 | `validation.json` |
| `validation.comparisons` | 248000 | `validation.json` |
| `profile.n_max` | 1200 | `error_profile.csv` |
| `profile.numpy.worst` | 4.1 ε | `error_profile.csv` |
| `profile.numpy.worst_n` | 1094 | `error_profile.csv` |
| `profile.scipy.worst` | 3.7 ε | `error_profile.csv` |
| `profile.scipy.worst_n` | 1091 | `error_profile.csv` |
| `profile.torch.worst` | 195 ε | `error_profile.csv` |
| `profile.torch.worst_n` | 596 | `error_profile.csv` |
| `comparison.lfilter.dsp_props` | 86 % | `comparison/summary.json` |
| `comparison.lfilter.params` | 100 % | `comparison/summary.json` |
| `comparison.lfilter.sop` | 100 % | `comparison/summary.json` |
| `comparison.lfilter.mutants` | 51 | `comparison/summary.json` |
| `comparison.upfirdn.dsp_props` | 72 % | `comparison/summary.json` |
| `comparison.upfirdn.params` | 97 % | `comparison/summary.json` |
| `comparison.upfirdn.sop` | 89 % | `comparison/summary.json` |
| `comparison.upfirdn.mutants` | 36 | `comparison/summary.json` |
| `iir_structure.named_ratio_min` | 1.1 | `iir_structure.json` |
| `iir_structure.named_ratio_max` | 2.8 | `iir_structure.json` |
| `iir_structure.random_ratio_min` | 0.62 | `iir_structure.json` |
| `iir_structure.random_ratio_median` | 2.0 | `iir_structure.json` |
| `iir_structure.random_ratio_max` | 5.7 | `iir_structure.json` |
| `iir_structure.random_gap_median` | 220 | `iir_structure.json` |
| `iir_structure.iir_coefficients.df1` | 7.1e5 ε | `iir_structure.json` |
| `iir_structure.iir_coefficients.df2t` | 1.9e5 ε | `iir_structure.json` |
| `iir_structure.iir_arithmetic.df1` | 1.5e6 ε | `iir_structure.json` |
| `iir_structure.iir_arithmetic.df2t` | 1.5e6 ε | `iir_structure.json` |
| `rediscovery.candidates` | 246 | `bugcorpus/triage.tsv` |
| `rediscovery.in_scope` | 14 | `bugcorpus/triage.tsv` |
| `rediscovery.bugs` | 12 | `rediscovery.json` |
| `rediscovery.found` | 7 | `rediscovery.json` |
| `rediscovery.found_all_seeds` | 6 | `rediscovery.json` |
| `rediscovery.seeds` | 3 | `rediscovery.json` |
| `rediscovery.examples` | 200 | `rediscovery.json` |
| `rediscovery.inputs_median` | 4.5 | `rediscovery.json` |
| `rediscovery.counterexample_median` | 2 | `rediscovery.json` |
| `rediscovery.found_seeds` | 20 | `rediscovery.json` |
| `rediscovery.small_counterexamples` | 15 | `rediscovery.json` |
| `rediscovery.nightly.bugs` | 5 | `rediscovery_nightly.json` |
| `rediscovery.nightly.found` | 0 | `rediscovery_nightly.json` |
| `rediscovery.complex.found` | 3 | `rediscovery_complex.json` |
| `rediscovery.complex.first_inputs` | 5, 132, 62 | `rediscovery_complex.json` |
| `automutation.mutants` | 701 | `automutation/summary.json` |
| `automutation.upstream` | 550 | `automutation/summary.json` |
| `automutation.dsp_default` | 398 | `automutation/summary.json` |
| `automutation.union` | 575 | `automutation/summary.json` |
| `automutation.both` | 373 | `automutation/summary.json` |
| `automutation.upstream_only` | 177 | `automutation/summary.json` |
| `automutation.dsp_only` | 25 | `automutation/summary.json` |
| `automutation.neither` | 126 | `automutation/summary.json` |
| `automutation.upstream_rate` | 78 % | `automutation/summary.json` |
| `automutation.dsp_default_rate` | 57 % | `automutation/summary.json` |
| `automutation.union_rate` | 82 % | `automutation/summary.json` |
| `automutation.upstream_only_not_reached` | 113 | `automutation/summary.json` |
| `automutation.upstream_only_reached` | 64 | `automutation/summary.json` |
| `automutation.dsp_survived_not_reached` | 144 | `automutation/summary.json` |
| `automutation.dsp_survived_reached` | 159 | `automutation/summary.json` |
| `automutation.hilbert_dsp_only` | 23 | `automutation/summary.json` |
| `automutation.hilbert_upstream_rate` | 65 % | `automutation/summary.json` |
| `automutation.hilbert_dsp_rate` | 83 % | `automutation/summary.json` |
| `automutation.dsp_fast` | 397 | `automutation/summary.json` |
| `automutation.lines_upstream` | 185 | `automutation/summary.json` |
| `automutation.lines_dsp` | 132 | `automutation/summary.json` |
| `automutation.rerun.mutants` | 701 | `automutation/rerun.json` |
| `automutation.rerun.changed` | 0 | `automutation/rerun.json` |
| `equivalent.dsp_survivors` | 303 | `automutation/equivalent.json` |
| `equivalent.dsp_survivors.documented` | 16 | `automutation/equivalent.json` |
| `equivalent.dsp_survivors.documented_applicable` | 190 | `automutation/equivalent.json` |
| `equivalent.dsp_survivors.released` | 34 | `automutation/equivalent.json` |
| `equivalent.dsp_survivors.released_applicable` | 303 | `automutation/equivalent.json` |
| `equivalent.reached_not_seen` | 64 | `automutation/equivalent.json` |
| `equivalent.reached_not_seen.documented` | 3 | `automutation/equivalent.json` |
| `equivalent.reached_not_seen.documented_applicable` | 33 | `automutation/equivalent.json` |
| `equivalent.reached_not_seen.released` | 17 | `automutation/equivalent.json` |
| `equivalent.reached_not_seen.released_applicable` | 64 | `automutation/equivalent.json` |
| `equivalent.upstream_only_not_reached` | 113 | `automutation/equivalent.json` |
| `equivalent.upstream_only_not_reached.documented` | 0 | `automutation/equivalent.json` |
| `equivalent.upstream_only_not_reached.documented_applicable` | 82 | `automutation/equivalent.json` |
| `equivalent.upstream_only_not_reached.released` | 0 | `automutation/equivalent.json` |
| `equivalent.upstream_only_not_reached.released_applicable` | 113 | `automutation/equivalent.json` |
| `equivalent.neither` | 126 | `automutation/equivalent.json` |
| `equivalent.neither.documented` | 13 | `automutation/equivalent.json` |
| `equivalent.neither.documented_applicable` | 75 | `automutation/equivalent.json` |
| `equivalent.neither.released` | 17 | `automutation/equivalent.json` |
| `equivalent.neither.released_applicable` | 126 | `automutation/equivalent.json` |
| `equivalent.reached_not_seen.decimate` | 11 | `automutation/equivalent.json` |
| `equivalent.reached_not_seen.decimate.documented` | 3 | `automutation/equivalent.json` |
| `equivalent.reached_not_seen.decimate.released` | 3 | `automutation/equivalent.json` |
| `equivalent.reached_not_seen.hilbert` | 6 | `automutation/equivalent.json` |
| `equivalent.reached_not_seen.hilbert.documented` | 0 | `automutation/equivalent.json` |
| `equivalent.reached_not_seen.hilbert.released` | 0 | `automutation/equivalent.json` |
| `equivalent.reached_not_seen.resample` | 16 | `automutation/equivalent.json` |
| `equivalent.reached_not_seen.resample.documented` | 0 | `automutation/equivalent.json` |
| `equivalent.reached_not_seen.resample.released` | 0 | `automutation/equivalent.json` |
| `equivalent.reached_not_seen.resample_poly` | 31 | `automutation/equivalent.json` |
| `equivalent.reached_not_seen.resample_poly.documented` | 0 | `automutation/equivalent.json` |
| `equivalent.reached_not_seen.resample_poly.released` | 14 | `automutation/equivalent.json` |
| `equivalent.dsp_documented` | 414 | `automutation/equivalent.json` |
| `equivalent.dsp_documented_rate` | 59 % | `automutation/equivalent.json` |
| `equivalent.union_documented` | 588 | `automutation/equivalent.json` |
| `equivalent.union_documented_rate` | 84 % | `automutation/equivalent.json` |
| `equivalent.dsp_released` | 432 | `automutation/equivalent.json` |
| `equivalent.dsp_released_rate` | 62 % | `automutation/equivalent.json` |
| `equivalent.union_released` | 592 | `automutation/equivalent.json` |
| `equivalent.union_released_rate` | 84 % | `automutation/equivalent.json` |
| `equivalent.reached_not_seen.released_survivors` | 47 | `automutation/equivalent.json` |
| `equivalent.fht.found` | 3 | `rediscovery_equivalent.json` |
| `equivalent.fht.first_inputs` | 10, 7, 3 | `rediscovery_equivalent.json` |
| `equivalent.fht.counterexample` | 3 | `rediscovery_equivalent.json` |
| `multichannel.lines_nd` | 134 | `automutation/multichannel.json` |
| `multichannel.dsp_survivors` | 39 | `automutation/multichannel.json` |
| `multichannel.dsp_survivors.reached_nd` | 171 | `automutation/multichannel.json` |
| `multichannel.dsp_survivors.with_released` | 73 | `automutation/multichannel.json` |
| `multichannel.reached_not_seen` | 14 | `automutation/multichannel.json` |
| `multichannel.reached_not_seen.reached_nd` | 64 | `automutation/multichannel.json` |
| `multichannel.reached_not_seen.with_released` | 31 | `automutation/multichannel.json` |
| `multichannel.upstream_only_not_reached` | 8 | `automutation/multichannel.json` |
| `multichannel.upstream_only_not_reached.reached_nd` | 8 | `automutation/multichannel.json` |
| `multichannel.upstream_only_not_reached.with_released` | 8 | `automutation/multichannel.json` |
| `multichannel.neither` | 17 | `automutation/multichannel.json` |
| `multichannel.neither.reached_nd` | 99 | `automutation/multichannel.json` |
| `multichannel.neither.with_released` | 34 | `automutation/multichannel.json` |
| `multichannel.dsp` | 437 | `automutation/multichannel.json` |
| `multichannel.dsp_rate` | 62 % | `automutation/multichannel.json` |
| `multichannel.union` | 592 | `automutation/multichannel.json` |
| `multichannel.union_rate` | 84 % | `automutation/multichannel.json` |
| `multichannel.dsp_released` | 471 | `automutation/multichannel.json` |
| `multichannel.dsp_released_rate` | 67 % | `automutation/multichannel.json` |
| `multichannel.union_released` | 609 | `automutation/multichannel.json` |
| `multichannel.union_released_rate` | 87 % | `automutation/multichannel.json` |
| `multichannel.v1.dsp_survivors` | 32 | `automutation/multichannel_v1.json` |
| `multichannel.default_axis` | 7 | `automutation/multichannel_v1.json` |
| `options.lines` | 177 | `automutation/options.json` |
| `options.dsp_survivors` | 177 | `automutation/options.json` |
| `options.dsp_survivors.reached` | 283 | `automutation/options.json` |
| `options.dsp_survivors.with_nd` | 188 | `automutation/options.json` |
| `options.dsp_survivors.with_nd_released` | 209 | `automutation/options.json` |
| `options.dsp_survivors.survivors` | 126 | `automutation/options.json` |
| `options.reached_not_seen` | 45 | `automutation/options.json` |
| `options.reached_not_seen.reached` | 64 | `automutation/options.json` |
| `options.reached_not_seen.with_nd` | 55 | `automutation/options.json` |
| `options.reached_not_seen.with_nd_released` | 59 | `automutation/options.json` |
| `options.reached_not_seen.survivors` | 19 | `automutation/options.json` |
| `options.upstream_only_not_reached` | 100 | `automutation/options.json` |
| `options.upstream_only_not_reached.reached` | 102 | `automutation/options.json` |
| `options.upstream_only_not_reached.with_nd` | 100 | `automutation/options.json` |
| `options.upstream_only_not_reached.with_nd_released` | 100 | `automutation/options.json` |
| `options.upstream_only_not_reached.survivors` | 13 | `automutation/options.json` |
| `options.neither` | 32 | `automutation/options.json` |
| `options.neither.reached` | 117 | `automutation/options.json` |
| `options.neither.with_nd` | 33 | `automutation/options.json` |
| `options.neither.with_nd_released` | 50 | `automutation/options.json` |
| `options.neither.survivors` | 94 | `automutation/options.json` |
| `options.upstream_only_not_reached.decimate` | 15 | `automutation/options.json` |
| `options.upstream_only_not_reached.decimate.mutants` | 15 | `automutation/options.json` |
| `options.upstream_only_not_reached.resample` | 61 | `automutation/options.json` |
| `options.upstream_only_not_reached.resample.mutants` | 67 | `automutation/options.json` |
| `options.upstream_only_not_reached.resample_poly` | 24 | `automutation/options.json` |
| `options.upstream_only_not_reached.resample_poly.mutants` | 31 | `automutation/options.json` |
| `options.dsp` | 575 | `automutation/options.json` |
| `options.dsp_rate` | 82 % | `automutation/options.json` |
| `options.union` | 607 | `automutation/options.json` |
| `options.union_rate` | 87 % | `automutation/options.json` |
| `options.dsp_nd` | 586 | `automutation/options.json` |
| `options.dsp_nd_rate` | 84 % | `automutation/options.json` |
| `options.union_nd` | 608 | `automutation/options.json` |
| `options.union_nd_rate` | 87 % | `automutation/options.json` |
| `options.dsp_nd_released` | 607 | `automutation/options.json` |
| `options.dsp_nd_released_rate` | 87 % | `automutation/options.json` |
| `options.union_nd_released` | 625 | `automutation/options.json` |
| `options.union_nd_released_rate` | 89 % | `automutation/options.json` |
| `gpu_fft.numpy_cpu.c128.worst` | 3.6 ε | `gpu_fft_profile.json` |
| `gpu_fft.numpy_cpu.c128.worst_n` | 1094 | `gpu_fft_profile.json` |
| `gpu_fft.numpy_cpu.c128.median` | 1.2 ε | `gpu_fft_profile.json` |
| `gpu_fft.numpy_cpu.c64.worst` | 0.34 ε | `gpu_fft_profile.json` |
| `gpu_fft.numpy_cpu.c64.worst_n` | 3 | `gpu_fft_profile.json` |
| `gpu_fft.numpy_cpu.c64.median` | 0.22 ε | `gpu_fft_profile.json` |
| `gpu_fft.cupy_gpu.c128.worst` | 3.6 ε | `gpu_fft_profile.json` |
| `gpu_fft.cupy_gpu.c128.worst_n` | 1094 | `gpu_fft_profile.json` |
| `gpu_fft.cupy_gpu.c128.median` | 1.5 ε | `gpu_fft_profile.json` |
| `gpu_fft.cupy_gpu.c64.worst` | 3.0 ε | `gpu_fft_profile.json` |
| `gpu_fft.cupy_gpu.c64.worst_n` | 124 | `gpu_fft_profile.json` |
| `gpu_fft.cupy_gpu.c64.median` | 1.5 ε | `gpu_fft_profile.json` |
| `baseline.killed` | 450 | `hypothesis_baseline/automutation.json` |
| `baseline.rate` | 64 % | `hypothesis_baseline/automutation.json` |
| `baseline.dsp_only` | 16 | `hypothesis_baseline/automutation.json` |
| `baseline.hypothesis_only` | 68 | `hypothesis_baseline/automutation.json` |
| `baseline.dsp_only_vs_both` | 2 | `hypothesis_baseline/automutation.json` |
| `baseline.hypothesis_or_upstream_rate` | 82 % | `hypothesis_baseline/automutation.json` |
| `baseline.any_rate` | 82 % | `hypothesis_baseline/automutation.json` |
| `baseline.resample` | 203 | `hypothesis_baseline/automutation.json` |
| `baseline.resample.dsp` | 157 | `hypothesis_baseline/automutation.json` |
| `baseline.resample.mutants` | 281 | `hypothesis_baseline/automutation.json` |
| `baseline.resample_poly` | 101 | `hypothesis_baseline/automutation.json` |
| `baseline.resample_poly.dsp` | 93 | `hypothesis_baseline/automutation.json` |
| `baseline.resample_poly.mutants` | 206 | `hypothesis_baseline/automutation.json` |
| `baseline.decimate` | 69 | `hypothesis_baseline/automutation.json` |
| `baseline.decimate.dsp` | 71 | `hypothesis_baseline/automutation.json` |
| `baseline.decimate.mutants` | 121 | `hypothesis_baseline/automutation.json` |
| `baseline.hilbert` | 77 | `hypothesis_baseline/automutation.json` |
| `baseline.hilbert.dsp` | 77 | `hypothesis_baseline/automutation.json` |
| `baseline.hilbert.mutants` | 93 | `hypothesis_baseline/automutation.json` |
| `baseline.median_seconds` | 5.3 | `hypothesis_baseline/automutation.json` |
| `baseline.timeouts` | 5 | `hypothesis_baseline/automutation.json` |
| `baseline.dsp_median_seconds` | 10.6 | `automutation/results.json` |
| `baseline.dsp_only_list` | decimate:636, decimate:637, decimate:644, decimate:670, resample:278, resample:290, resample_poly:472, resample_poly:474, resample_poly:485, resample_poly:488 | `hypothesis_baseline/automutation.json` |
| `baseline.options_off.killed` | 293 | `hypothesis_baseline/automutation_options_off.json` |
| `baseline.options_off.rate` | 42 % | `hypothesis_baseline/automutation_options_off.json` |
| `baseline.options_off.dsp_only` | 110 | `hypothesis_baseline/automutation_options_off.json` |
| `baseline.options_off.hypothesis_only` | 5 | `hypothesis_baseline/automutation_options_off.json` |
| `baseline.options_off.dsp_only_vs_both` | 2 | `hypothesis_baseline/automutation_options_off.json` |
| `baseline.options_off.hypothesis_or_upstream_rate` | 82 % | `hypothesis_baseline/automutation_options_off.json` |
| `baseline.options_off.any_rate` | 82 % | `hypothesis_baseline/automutation_options_off.json` |
| `baseline.options_off.resample` | 66 | `hypothesis_baseline/automutation_options_off.json` |
| `baseline.options_off.resample.dsp` | 157 | `hypothesis_baseline/automutation_options_off.json` |
| `baseline.options_off.resample.mutants` | 281 | `hypothesis_baseline/automutation_options_off.json` |
| `baseline.options_off.resample_poly` | 85 | `hypothesis_baseline/automutation_options_off.json` |
| `baseline.options_off.resample_poly.dsp` | 93 | `hypothesis_baseline/automutation_options_off.json` |
| `baseline.options_off.resample_poly.mutants` | 206 | `hypothesis_baseline/automutation_options_off.json` |
| `baseline.options_off.decimate` | 65 | `hypothesis_baseline/automutation_options_off.json` |
| `baseline.options_off.decimate.dsp` | 71 | `hypothesis_baseline/automutation_options_off.json` |
| `baseline.options_off.decimate.mutants` | 121 | `hypothesis_baseline/automutation_options_off.json` |
| `baseline.options_off.hilbert` | 77 | `hypothesis_baseline/automutation_options_off.json` |
| `baseline.options_off.hilbert.dsp` | 77 | `hypothesis_baseline/automutation_options_off.json` |
| `baseline.options_off.hilbert.mutants` | 93 | `hypothesis_baseline/automutation_options_off.json` |
| `baseline.options_off.median_seconds` | 4.3 | `hypothesis_baseline/automutation_options_off.json` |
| `baseline.options_off.timeouts` | 5 | `hypothesis_baseline/automutation_options_off.json` |
| `baseline.lines` | 65 | `hypothesis_baseline/automutation/test_baseline.py` |
| `baseline.dsp_lines` | 23 | `automutation/dsp_tests/test_declarations.py` |
| `baseline.hand.killed` | 31 | `hypothesis_baseline/hand_mutants.json` |
| `baseline.hand.total` | 31 | `hypothesis_baseline/hand_mutants.json` |
| `baseline.hand.false_alarms` | 0 | `hypothesis_baseline/hand_mutants.json` |
| `baseline.hand.seconds` | 27 | `hypothesis_baseline/hand_mutants.json` |
| `baseline.hand.dsp_seconds` | 189 | `mutant_results.json` |
| `baseline.hand.lines` | 89 | `hypothesis_baseline/hand_tests.py` |
| `baseline.rediscovery.found` | 5 | `hypothesis_baseline/rediscovery.json` |
| `baseline.rediscovery.dsp_found` | 7 | `hypothesis_baseline/rediscovery.json` |
| `baseline.rediscovery.bugs` | 12 | `hypothesis_baseline/rediscovery.json` |
| `baseline.rediscovery.dsp_only` | scipy-decimate-dlti, scipy-resample-complex | `hypothesis_baseline/rediscovery.json` |
| `baseline.rediscovery.hypothesis_only` | none | `hypothesis_baseline/rediscovery.json` |
| `baseline.precision.fft_twiddles` | 5.2e6 ε | `hypothesis_baseline/precision.json` |
| `baseline.precision.fft_twiddles.dsp` | 90 ε | `hypothesis_baseline/precision.json` |
| `baseline.precision.iir_coefficients` | 9.6e7 ε | `hypothesis_baseline/precision.json` |
| `baseline.precision.iir_coefficients.dsp` | 7.1e5 ε | `hypothesis_baseline/precision.json` |
| `baseline.precision.iir_arithmetic` | 2.0e8 ε | `hypothesis_baseline/precision.json` |
| `baseline.precision.iir_arithmetic.dsp` | 3.0e6 ε | `hypothesis_baseline/precision.json` |
| `baseline.precision.resampler_taps` | never | `hypothesis_baseline/precision.json` |
| `baseline.precision.resampler_taps.dsp` | never | `hypothesis_baseline/precision.json` |
| `baseline.precision.resampler_arithmetic` | never | `hypothesis_baseline/precision.json` |
| `baseline.precision.resampler_arithmetic.dsp` | 1.1e5 ε | `hypothesis_baseline/precision.json` |
| `baseline.precision.streaming_state` | never | `hypothesis_baseline/precision.json` |
| `baseline.precision.streaming_state.dsp` | 7.1e3 ε | `hypothesis_baseline/precision.json` |
| `baseline.precision.fft_radix2_recursive_twiddles` | 0/3 | `hypothesis_baseline/precision.json` |
| `baseline.precision.fft_radix2_recursive_twiddles.dsp` | 0/3 | `hypothesis_baseline/precision.json` |
| `baseline.precision.fft_radix2_recursive_twiddles.loss` | 19 ε | `hypothesis_baseline/precision.json` |
| `baseline.precision.fft_radix2_single_twiddles` | 3/3 | `hypothesis_baseline/precision.json` |
| `baseline.precision.fft_radix2_single_twiddles.dsp` | 3/3 | `hypothesis_baseline/precision.json` |
| `baseline.precision.fft_radix2_single_twiddles.loss` | 2.5e8 ε | `hypothesis_baseline/precision.json` |
| `baseline.precision.fft_naive_dft_unreduced` | 0/3 | `hypothesis_baseline/precision.json` |
| `baseline.precision.fft_naive_dft_unreduced.dsp` | 3/3 | `hypothesis_baseline/precision.json` |
| `baseline.precision.fft_naive_dft_unreduced.loss` | 800 ε | `hypothesis_baseline/precision.json` |
| `baseline.precision.fft_goertzel` | 0/3 | `hypothesis_baseline/precision.json` |
| `baseline.precision.fft_goertzel.dsp` | 3/3 | `hypothesis_baseline/precision.json` |
| `baseline.precision.fft_goertzel.loss` | 1.4e4 ε | `hypothesis_baseline/precision.json` |
| `baseline.precision.iir_single_coefficients` | 3/3 | `hypothesis_baseline/precision.json` |
| `baseline.precision.iir_single_coefficients.dsp` | 3/3 | `hypothesis_baseline/precision.json` |
| `baseline.precision.iir_single_coefficients.loss` | 7.1e9 ε | `hypothesis_baseline/precision.json` |
