# Phase 1 NNUE speed check

The release comparison used Aegis-Run4.exe and Aegis-Phase1.exe on a Ryzen 7 250. Each engine searched Kiwipete and five opening positions at depth 12, one thread, 16 MB hash. Each pass cleared the hash and history before each position. The order of engines alternated. All best moves, scores, principal variations and node counts agreed between builds. No games were played.

| Network | Nodes per pass | Run 4 times (ms) | Phase 1 times (ms) | Change in throughput |
|---|---:|---|---|---:|
| Run 4, 512 | 682105 | 218 187 194 187 190 183 | 213 197 187 189 183 189 | −0.3% |
| Expanded SCReLU, 1024 | 682105 | 283 271 276 268 276 267 | 274 272 266 271 266 269 | +1.3% |
| Expanded PairwiseMul, 1024 | 682105 | 265 268 266 260 280 268 | 261 262 265 269 290 261 | +1.3% |
| Earlier trained mirrored SCReLU, 1024 | 737005 | 313 314 307 309 325 328 | 295 286 291 288 297 298 | +7.0% |

Throughput uses nodes divided by median pass time. Compare builds within a row. The older mirrored network is a speed fixture only. Its result cannot predict the gain for an untrained Phase 1 candidate. Short runs are sensitive to clock speed and background work.

From the repository root, the first command builds both expanded fixtures in a temporary directory. The second uses the existing older V2 network.

```powershell
python -B tests/nnue_speed.py Aegis-Run4.exe Aegis-Phase1.exe --runs 6
python -B tests/nnue_speed.py Aegis-Run4.exe Aegis-Phase1.exe --runs 6 --net nn_best.bin
```

## SHA-256

```
25ebebcc108fb9fd96706c992758b5a9d5cba8b48b2a591022c3b7898bb06663  Aegis-Run4.exe
29a009c4c4520d4379c9e8db57fe386f0025f12231b817bd8b7ae5f58ea382a7  Aegis-Phase1.exe
7816b62040ba7fd7d09142eb126e88b80f3bee861168eb833aaf69d4e153be08  nn_run4.bin
fa7e269c75361b950afba278e960d4f9ab30dcd6ba9bfa5a29f899ea149bde1f  nn_best.bin
```
