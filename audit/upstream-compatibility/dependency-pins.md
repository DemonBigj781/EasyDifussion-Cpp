# Dependency pins

Reported published baseline as of 2026-12-15 (before documentation changes): main `385f8176`, Theory `aa54da09`. Both: diffusion `6b3edaaf`, diffusion GGML `e20c3a14` (0.19.0), llama.cpp `c589f0ed` (GGML 0.22.0). Planned unified GGML 1.1.1 is not a verified published pin. Published architecture uses process isolation; local unified middleware unverified.

Sources: [diffusion snapshot](../../source/sdkit3-port-source/SOURCE_SNAPSHOT.md), [llama snapshot](../../source/llama.cpp/SOURCE_SNAPSHOT.md).

Latest reported upstream baseline: [SD bb5af6a8](https://github.com/leejet/stable-diffusion.cpp/commit/bb5af6a8ae0eb55b76586a1b0874e11dfdd701b3), [GGML d314a447](https://github.com/ggml-org/ggml/commit/d314a447da2df37401c19a97b6fa07d287fcf0ca), [llama 17cc8466](https://github.com/ggml-org/llama.cpp/commit/17cc84664dc95481dbd1dd3bf207a67a81261269).

## 2026-12-16 verified upstream baseline

- [SD c48ce010](https://github.com/leejet/stable-diffusion.cpp/commit/c48ce0100162b7ee95638844b5d21602b5f7f4fc)
- [GGML 1.3.0 — 1b7fc2e9](https://github.com/ggml-org/ggml/commit/1b7fc2e968acd728a254926a97e673ce375e0942)
- [llama.cpp 1.2.0 — b3f8560b](https://github.com/ggml-org/llama.cpp/commit/b3f8560b569941c7867bbbf7be9c6f90af2e7c7c) (bundled GGML 1.3.0)

Main pre-audit head 9eed9d07, Theory aa54da09; Main changes since 385f8176 are documentation only. Both snapshot files independently rechecked and identical across branches. Published pins unchanged. See [full report](reports/2026-12-16.md).

## 2026-12-17 verified upstream baseline

- [SD 25168e5e](https://github.com/leejet/stable-diffusion.cpp/commit/25168e5e7ed004ebe3de90a877b0b1bd98217a91)
- [GGML 1.3.0 — 1b7fc2e9](https://github.com/ggml-org/ggml/commit/1b7fc2e968acd728a254926a97e673ce375e0942) unchanged
- [llama 60b2c974](https://github.com/ggml-org/llama.cpp/commit/60b2c9740170f9322eb8cde9095f5448a6cb6247)

Main pre-audit 6ca4ecfb, Theory aa54da09; both source snapshots rechecked and unchanged. New llama bundled backend changes not in standalone GGML. See [report](reports/2026-12-17.md).


## 2026-12-18 verified upstream baseline

- [SD 9496c7b7](https://github.com/leejet/stable-diffusion.cpp/commit/9496c7b72441f32fc82c5628110cc4a408000b3e)
- [GGML 1.3.0 — 1b7fc2e9](https://github.com/ggml-org/ggml/commit/1b7fc2e968acd728a254926a97e673ce375e0942) unchanged
- [llama ef5421c5](https://github.com/ggml-org/llama.cpp/commit/ef5421c58de4dc8a16d43b920701f5e83589621c)

Main pre-audit dafd50bd, Theory aa54da09; both source snapshots rechecked, unchanged. See [report](reports/2026-12-18.md).


## 2026-12-19 verified upstream baseline

- [SD 7138cbe9](https://github.com/leejet/stable-diffusion.cpp/commit/7138cbe990a5066eadf9fdfe76865cd031a4cb87); bundled GGML gitlink changed to 3cbf201fbbbd6fadf41a9fae10a972d996a1329a at 83a40846.
- [GGML 1.3.0 — 1b7fc2e9](https://github.com/ggml-org/ggml/commit/1b7fc2e968acd728a254926a97e673ce375e0942) unchanged.
- [llama 8f3abefc](https://github.com/ggml-org/llama.cpp/commit/8f3abefc738d5bd2a69160ec861281716094ece5).

Main pre-audit 4b1c137d, Theory aa54da09; both snapshots re-read, unchanged. See [report](reports/2026-12-19.md).


## 2026-12-20 verified upstream baseline

- [SD 3bde50d5](https://github.com/leejet/stable-diffusion.cpp/commit/3bde50d5f0dc2b148b37b8bd154fb72930a9beb8); bundled GGML gitlink advanced to a40bdf1511f543cf722e34be2378e80351c90835 at cfe66d91.
- [GGML 1.3.0 — 1b7fc2e9](https://github.com/ggml-org/ggml/commit/1b7fc2e968acd728a254926a97e673ce375e0942) unchanged.
- [llama f8de6578](https://github.com/ggml-org/llama.cpp/commit/f8de65784b4bce0bf7e1782e15daa7f7e19c11aa).

Main pre-audit 8169257d, Theory aa54da09; both snapshot files reread and unchanged. [Report](reports/2026-12-20.md).

## 2026-12-21 verified upstream baseline

- [SD f5917dd2](https://github.com/leejet/stable-diffusion.cpp/commit/f5917dd27b6297f65683d1d8aaabf1990dc21e60)
- [GGML 1.3.0 — 1b7fc2e9](https://github.com/ggml-org/ggml/commit/1b7fc2e968acd728a254926a97e673ce375e0942) unchanged.
- [llama 7eac9b58](https://github.com/ggml-org/llama.cpp/commit/7eac9b583139229f67dffd2c5d50f007d6ced695)

Main pre-audit bea7a8a1, Theory aa54da09; both snapshots reread, unchanged. New bundled llama changes not in standalone 1.3.0. [Report](reports/2026-12-21.md).

## 2026-12-22 verified baseline and new Main source gitlinks

- [SD 96eeca11](https://github.com/leejet/stable-diffusion.cpp/commit/96eeca11791fd14f30ef355706e9f9221aa99b4d) (+4 since Dec 21).
- [GGML 1.3.0 — 1b7fc2e9](https://github.com/ggml-org/ggml/commit/1b7fc2e968acd728a254926a97e673ce375e0942) unchanged.
- [llama de66854b](https://github.com/ggml-org/llama.cpp/commit/de66854b32405bd7a174e32a4b7f6782cc960ed9) (+44).

Main pre-audit 8170f63c27d89242b3f7526c21cbc4a65d5f28fe; Theory aa54da093aeeb9fa9ce34163f73d5797c31c316d. Legacy snapshots unchanged on both; Main now also pins third_party SD 3b0426f7faf6256d1dbfa2046330cb2dc0c25861, GGML 1b7fc2e968acd728a254926a97e673ce375e0942, llama 7eac9b583139229f67dffd2c5d50f007d6ced695, SDKit de8ff820431358343338ee4363a5fb998e8240a4, KoboldCpp bc74893ef2ea394273bdc0a43bb4368a85d13151. [Gitlink commit](https://github.com/DemonBigj781/EasyDifussion-Cpp/commit/12a82fb3640e301140df764dc57a4fe7d5fc4ade). SD pin 135 commits behind upstream, llama 44; GGML matches. CPU pair qualification documented by project, not reproduced; llama reference unqualified. Existing runtime selection unchanged; no pin changes by this audit. See [report](reports/2026-12-22.md).

## 2026-12-23 verified upstream baseline

- [SD addada67](https://github.com/leejet/stable-diffusion.cpp/commit/addada676a2a1f23b49c69ad416185b72b74084d) (+6).
- [GGML v1.3.0 — 1b7fc2e9](https://github.com/ggml-org/ggml/commit/1b7fc2e968acd728a254926a97e673ce375e0942) unchanged.
- [llama 70138320](https://github.com/ggml-org/llama.cpp/commit/70138320ccbce7c21f6a59cb34c2d01f786dbbbe) (+44).

Main pre-audit 07181a82aa726b748345a5c93dd20f7d408eedcb; Theory aa54da093aeeb9fa9ce34163f73d5797c31c316d. Main compare since previous pre-audit head contains only audit documentation, Theory head unchanged, so all previous source gitlinks and legacy snapshot pins carry forward. Candidate SD and llama gaps now 141 and 88 respectively (prior verified gaps plus today's linear deltas). Existing process-separated runtime and staged CPU pair policy unchanged. See [report](reports/2026-12-23.md).

## 2026-12-24 verified upstream baseline

- [SD 9e162c72](https://github.com/leejet/stable-diffusion.cpp/commit/9e162c72a1556fcfa98e91a4b4344b4a9def43d0) (+14); fork GGML gitlink advanced to [26f3353c](https://github.com/leejet/ggml/commit/26f3353cd91d165d3668419079b8e79e33454747) (+1).
- [Standalone GGML v1.3.0 — 1b7fc2e9](https://github.com/ggml-org/ggml/commit/1b7fc2e968acd728a254926a97e673ce375e0942) unchanged.
- [llama 3eb48dc7](https://github.com/ggml-org/llama.cpp/commit/3eb48dc7ea7bfedc76724ce88c37ac02825f268d) (+31).

Main pre-audit 1aa47495359fbf79341a9b47577b52c1125700f8; Theory aa54da093aeeb9fa9ce34163f73d5797c31c316d. Main since prior pre-audit head changed only audit docs; all source gitlinks, legacy pins and published adapter policy unchanged. Candidate gaps SD 155, llama 119 (prior verified gaps plus linear deltas). No new qualification. See [report](reports/2026-12-24.md).

## 2026-12-25 verified upstream baseline

- [SD 0a45f1ec](https://github.com/leejet/stable-diffusion.cpp/commit/0a45f1ec4c4dde81ac8fe1b231bed42756498649) (+5); fork gitlink unchanged.
- [Standalone GGML v1.3.0 — 1b7fc2e9](https://github.com/ggml-org/ggml/commit/1b7fc2e968acd728a254926a97e673ce375e0942) unchanged.
- [llama 5090ef28](https://github.com/ggml-org/llama.cpp/commit/5090ef2882aa8c665218b633b840ef48afd186c0) (+21).

Main pre-audit e46857eed9d96e271d58345a2d71a91f43379bab; Theory aa54da093aeeb9fa9ce34163f73d5797c31c316d. Main compare since prior pre-audit head changes only audit docs; Theory unchanged. Published source gitlinks, legacy snapshots and adapter policy carry forward. Candidate gaps SD 160, llama 140 (previous verified gaps plus linear deltas). No new qualification. See [report](reports/2026-12-25.md).


## 2026-12-26 verified upstream heads

- [SD bebb0a45](https://github.com/leejet/stable-diffusion.cpp/commit/bebb0a4509292fc20014e7a8d1a980a65f442a07) (+29).
- [Standalone GGML v1.3.0 — 1b7fc2e9](https://github.com/ggml-org/ggml/commit/1b7fc2e968acd728a254926a97e673ce375e0942) unchanged.
- [llama 9835ebd0](https://github.com/ggml-org/llama.cpp/commit/9835ebd03ce75497e8c6ab04397d1ef4a5c47ebe) (+11).
- SD fork [b9f0f9d8](https://github.com/leejet/ggml/commit/b9f0f9d86200025a4118a83cf6e8174c7a43b8cf), advanced by SD 9750dbd3, version 1.0.0 to 1.3.0, ancestry +522 including historical imports; partial review only, distinct from standalone.

Main pre-audit b82cfe0da490d9062dc9398ca308e110c501e333; Theory aa54da093aeeb9fa9ce34163f73d5797c31c316d. Main changed only audit docs, Theory unchanged; previous actual source pins and process-separated adapter policy carry forward. Candidate gaps SD 189, llama 151 (linear deltas). Matching GGML version numbers do not establish ABI compatibility. See [report](reports/2026-12-26.md).


## 2026-12-27 verified upstream heads

- [SD f8259ead](https://github.com/leejet/stable-diffusion.cpp/commit/f8259eadbe58147143cc48914585ba7b1e2e0f82) (+14).
- [Standalone GGML 1.3.0 — 1b7fc2e9](https://github.com/ggml-org/ggml/commit/1b7fc2e968acd728a254926a97e673ce375e0942) unchanged.
- [llama 3c13a6e3](https://github.com/ggml-org/llama.cpp/commit/3c13a6e30951f860e91391cc898ed1407daa3c73) (+10).
- SD fork gitlink b9f0f9d86200025a4118a83cf6e8174c7a43b8cf unchanged in SD comparison.

Main pre-audit a4e812e76fb6bf351756247965ca47832a5c65fc; Theory aa54da093aeeb9fa9ce34163f73d5797c31c316d. Main changed only audit docs since prior baseline; Theory unchanged. Actual pins and published process-separated adapter architecture carry forward. Candidate gaps SD 203, llama 161 (linear deltas). SD now defaults source GGML CUDA FA K/V kernel types to f16-f16 if not configured; shared builds must explicitly select all required types. No new qualification. See [report](reports/2026-12-27.md).

## 2026-12-28 verified upstream baseline

- [SD 400a5305](https://github.com/leejet/stable-diffusion.cpp/commit/400a53052b71177602590abfb33f8a39829d7d0a) (+2); patched GGML gitlink [1b15aef8](https://github.com/leejet/ggml/commit/1b15aef807daf06dd5b1818970f53a1f1855fc73) (+1).
- [Standalone GGML 1.3.0](https://github.com/ggml-org/ggml/commit/1b7fc2e968acd728a254926a97e673ce375e0942) unchanged.
- [llama 252282aa](https://github.com/ggml-org/llama.cpp/commit/252282aaaa6bd9c04b2c07d3c9f6963640cb0643) (+21).

Main pre-audit d2b42755f3c6fd77af283cb0c307e973150974e0; Theory aa54da093aeeb9fa9ce34163f73d5797c31c316d. Main comparison only audit docs; Theory unchanged. All prior pins and published process isolation carry forward. Candidate gaps SD 205, llama 182. No new qualification. [Report](reports/2026-12-28.md).

## 2026-12-29 verified upstream baseline

- [SD 400a5305](https://github.com/leejet/stable-diffusion.cpp/commit/400a53052b71177602590abfb33f8a39829d7d0a) unchanged; pinned patched GGML 1b15aef807daf06dd5b1818970f53a1f1855fc73 unchanged.
- [Standalone GGML 1.3.0](https://github.com/ggml-org/ggml/commit/1b7fc2e968acd728a254926a97e673ce375e0942) unchanged.
- [llama 3234c400 (b13800)](https://github.com/ggml-org/llama.cpp/commit/3234c400b5191de9bab75da54f77ef7c700f6f34) (+48/0).

Main pre-audit bb1299b84c6a5cd1d13070e54cbd5b9f02ff71f4; Theory aa54da093aeeb9fa9ce34163f73d5797c31c316d. Main changed exactly five audit docs since prior pre-audit head; Theory unchanged. All actual pins and published process isolation carry forward. Candidate gaps SD 205, llama 230. No new qualification. [Report](reports/2026-12-29.md).

## 2026-12-30 verified upstream baseline

- SD [400a5305](https://github.com/leejet/stable-diffusion.cpp/commit/400a53052b71177602590abfb33f8a39829d7d0a) unchanged; actual patched gitlink [1b15aef8](https://github.com/leejet/ggml/commit/1b15aef807daf06dd5b1818970f53a1f1855fc73) independently reread. Release master-1352-400a530.
- Standalone GGML [v1.3.0 / 1b7fc2e9](https://github.com/ggml-org/ggml/commit/1b7fc2e968acd728a254926a97e673ce375e0942) unchanged.
- llama [2f90a7aa](https://github.com/ggml-org/llama.cpp/commit/2f90a7aabacd3f91af8b36eac0fc86806883a325) (+21), observed prerelease b13815, non-prerelease v1.2.0. Bundled backend changes not standalone GGML.
- Main pre-audit 030012701e2bb04408ef0186d147a9e2bc9fff67; Theory aa54da093aeeb9fa9ce34163f73d5797c31c316d unchanged. Prior Main delta audit-only; both source snapshots and staged Main gitlinks rechecked, unchanged. Candidate SD/llama gaps 205/251, respectively. No actual pin change. [Report](reports/2026-12-30.md), [migration map](migration-map.md).


## 2026-12-31 observed candidates (documentation only)

Main pre-audit 89456e33d68a9ec1494a0cbc3e4e6196ac2ea436; Theory aa54da093aeeb9fa9ce34163f73d5797c31c316d. Main compare shows only six previous audit docs changed; actual pins unchanged. SD HEAD 400a53052b71177602590abfb33f8a39829d7d0a, actual fork gitlink 1b15aef807daf06dd5b1818970f53a1f1855fc73 unchanged. Standalone GGML HEAD [f60c9ab38a8d62bbc237960727709361c9bbb0fe](https://github.com/ggml-org/ggml/commit/f60c9ab38a8d62bbc237960727709361c9bbb0fe), source version 1.4.0, 290 ahead of staged/released 1.3.0; latest published release still 1.3.0. llama HEAD d175e9b782f77cc0caad010ecb8c0093a4ab5e5c, 39 ahead of yesterday; b13855 prerelease at 2698071151b050402ec2af3096b1c3669271e95a, latest non-prerelease v1.2.0 unchanged. Exact comparisons in [report](reports/2026-12-31.md). No pin promotion.

## 2027-01-01 verified upstream baseline

- SD [400a53052b71177602590abfb33f8a39829d7d0a](https://github.com/leejet/stable-diffusion.cpp/commit/400a53052b71177602590abfb33f8a39829d7d0a), unchanged; actual patched GGML 1b15aef807daf06dd5b1818970f53a1f1855fc73 unchanged.
- Standalone GGML [v1.4.0](https://github.com/ggml-org/ggml/releases/tag/v1.4.0) now released at previously observed f60c9ab38a8d62bbc237960727709361c9bbb0fe.
- llama master [7f5d6806daf908a21f9ce87afc5ef23eb6e5086e](https://github.com/ggml-org/llama.cpp/commit/7f5d6806daf908a21f9ce87afc5ef23eb6e5086e) (+25); stable [v1.3.0](https://github.com/ggml-org/llama.cpp/releases/tag/v1.3.0) f1abd29bce8675f9c57a8d970e8a520b37f87b2a, bundled GGML 1.4.0; visible prerelease b13880 at 2836c22f36f803f83b7bf6804f52f3d8ace96562.
- Main pre-audit 62929da2e8a1226824fae2d050786eb67a8e6182, six audit docs only since previous baseline; Theory aa54da093aeeb9fa9ce34163f73d5797c31c316d unchanged. Actual legacy and staged source pins unchanged. Release milestone is not shared SD ABI qualification. [Report](reports/2027-01-01.md).

## 2027-01-02 verified baseline

- [SD 46b35a91792ea73ba31313020ab2fbc63a20a4f9](https://github.com/leejet/stable-diffusion.cpp/commit/46b35a91792ea73ba31313020ab2fbc63a20a4f9) seven ahead; published release master-1352-400a530 unchanged.
- Actual SD GGML gitlink [029222dded0e3789eea5dce580a86784cd493968](https://github.com/leejet/ggml/commit/029222dded0e3789eea5dce580a86784cd493968) changed in [ec7ae4c1cd891f5a7e86b104f325faac8c5cb0f4](https://github.com/leejet/stable-diffusion.cpp/commit/ec7ae4c1cd891f5a7e86b104f325faac8c5cb0f4); default fork branch 1b7fc2e968acd728a254926a97e673ce375e0942 is not the gitlink. New scratch pointer/flag require matching library and headers.
- [GGML f60c9ab38a8d62bbc237960727709361c9bbb0fe](https://github.com/ggml-org/ggml/commit/f60c9ab38a8d62bbc237960727709361c9bbb0fe) unchanged v1.4.0; [llama 38004c66c115636ed1c281e4f0d941f1da4bd963](https://github.com/ggml-org/llama.cpp/commit/38004c66c115636ed1c281e4f0d941f1da4bd963) 28 ahead; b13909 at 87ef6595c49b65301640336671e7324e366ea6ef, stable v1.3.0.
- Main 002773337af4ac1f27db40451275ffa5a12f8105: docs-only since last baseline; Theory aa54da093aeeb9fa9ce34163f73d5797c31c316d identical. Published staged/legacy pins unchanged. Other SD gitlinks unchanged per delta but exact hashes not retrieved; no full dependency closure. [Report](reports/2027-01-02.md).
