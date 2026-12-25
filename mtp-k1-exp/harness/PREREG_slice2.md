<!-- TASK-172: PREREG_slice2 초안 — MTP 층 조각(믹서 적재·프롬프트 KV 채움·초안·구멍 채움·그림자→라이브·NPU 수락률·타이밍). architect Slice2Prereg 작성 2026-12-23, 읽기 전용(서버 실행·파일 수정 없음, ssh cat/ls만). final-reviewer 대조 뒤 지휘가 PREREG_slice2.md로 sha 고정(FAIL-068). -->
# PREREG_slice2 (초안) — MTP K=1 설계 v3 둘째 조각: MTP 층 연결과 라이브 투기 decode (TASK-172)

- **상태**: 최종 문안(지휘 검토 final-reviewer GO-with-fixes·qwen4 조건부 반영, 열린 결정 5개는 §5 고정 규칙 R1~R5로 확정). 지휘가 sha 고정한다. 고정 전에는 어떤 정확성 실행도 내지 않는다(FAIL-068). 고정은 `out/PREREG_slice2.sha256`(이 파일)과 단계별 파일 목록 `out/PREREG_slice2_files_stage<N>.sha256`(선례 `out/PREREG_slice1_files_stage2a.sha256` 등)로 한다.
- 표기: `[추론]` 계산·판단, `[미확인]` 원문·실행으로 닫지 못한 것. "줄"은 내가 읽은 파일의 줄이다. 수치 예측은 판정값이 아니다.
- 근거 약어: v3=`handoff/serving/task170/MTP_DESIGN_v3_DRAFT.md`, P1=`PREREG_slice1.md`, AD=`PREREG_E3_ADDENDUM.md`, UV=`PREREG_U5V.md`, E=`serving/qwen4_port/engine/engine.py`(봉인 sha a01e4c8d…), VE=`engine/mtp_v2_engine.py`, VM=`engine/mtp_v2_model.py`, VH=`engine/mtp_v2_host.py`, SU=`kernels/sdk_units.py`, ST=`engine/state.py`, P4=`engine/p4_layer.py`, TOLM=`out/tol_mtp_qwen4_35b_a3b_fp8.json`(sha fb8eba65…, `out/tol_mtp.sha256`), E3S=`out/e3_pair_u5v/stats.json`, BS=`handoff/serving/task170/out/b_pair/stats.json`.
- **gap-check(실행함, TASK-172)**: "MTP K=1 조각 2 사전 등록 MTP 믹서 적재 프롬프트 KV 채움 U17 T128 초안 구멍 채움 그림자 라이브 NPU 수락률 타이밍". 기록·노트에서 DEC-143/144/145, TASK-172 중간 결과 노트:51("MTP 층 조각은 아직 하지 않았다")만 걸렸고 조각 2 사전 등록 문서는 없다. gap-check 결과 말미 안내대로 동의어 재검색은 하지 않았다.
- 적용 기록: DEC-143(U9 S*=1.15, U10 MTP 층만 DEC-077), DEC-144(MTP 허용 오차 고정), DEC-145(안 B U5v), DEC-077, DEC-082:37, DEC-089 §3 부분 개정·TPOT 정의(DEC-089:32,68), DEC-090:39, KN-001·022·025·034·044, FAIL-031·067·068·069·079·080·101. 기간은 서버 job 실측 벽시간으로만 추정한다(FAIL-070). 코드 작성·수리 시간은 추정하지 않는다.
- 기준 상태(조각 1b 종료): V2(2토큰) verify는 U5v 경로로 G1·G2·G3·short4·E3 PASS. 팔 B verify 라운드 평균 16.054 ms, 봉인 팔 A ITL 평균 16.580 ms, D̄ −0.525 ms, sd_d 1.036(E3S `cells.A0@1.numbers`; ITL_A sd 0.723, RW_B sd 0.682, 블록 상관 −0.09 — E3S `per_block`에서 내가 계산). verify는 지금 **오라클 초안**(저장된 봉인 greedy 토큰, teacher forcing)으로만 돌았다(AD §2).

## 0. 이 조각이 닫는 질문
1. MTP 층(U17 → MTP 블록 → MTP 믹서 U15 → 공유 lm_head U16)이 NPU 서빙 엔진 안에서 맞게 돌고, NPU 수락률이 CPU 0.829(대화 글 14개, `mtp_accept_tf_chat_r1.json` `pooled.generated.rate` 0.8286)와 같은 수준인가(R-M5, v3:234).
2. 실제 초안이 V2(u5v) verify를 구동해도 MTP 끔(같은 V2 프로그램, 매 라운드 n=1)과 토큰·로짓이 바이트 동일한가(R-M1).
3. 봉인 b1 대비 확정 토큰당 시간(TPOT)이 S* = 1.15 이상인가(DEC-143 U9).

## 1. 범위와 재사용·신규
### 1.1 포함 (v3:72,74-79,252, DEC-143)
- **믹서 적재**: MTP0 유닛의 전용 `hyper_connection_mixer.*` 3개를 `_load_shared`의 본체 믹서와 같은 방식으로 올린다(E:1008-1012; 변환 경로 `layout/convert_sdk_layout.py:223-224` → `:555-562`: `mtp.` 접두 텐서는 `mtp_top.`으로 모였다가 접두를 떼고 MTP0 단위에 들어간다). `U15 "decode"` Kern의 resident 인자 1·2·3(E:1011-1012)에 새 resident 세트 `mtp_mixer`를 둔다. 초안 로짓은 U15(mtp_mixer) → U16(본체 lm_head, 공유, E:1009)이다. [미확인] MTP 믹서가 NPU 엔진에서 돈 적은 없다(TASK-103 P4는 MTP 층 hc_out까지만, V103:319; CF §3).
- **MTP 층 적재**: `Engine._load_layer(40)`(E:1030-1057: MTP0 상태, `w[40]["mtp_in"]`=U17 가중치)과 MTP 상태 resident(KV·tail·ck, E:1074-1078 형태)를 새 모듈이 **Engine.layers에 40을 넣지 않고** 따로 만든다. 이유: `Engine.decode`·`prefill`이 `self.layers` 전부를 본체로 돌려(E:1390-1391,1413-1414) 40을 넣으면 MTP 층이 본체 사슬에 들어간다. V2Engine도 층 40을 거부하고(VE:147-149) 내부 `E.Engine(rt, layers, …)`를 0..39로 만든다(VE:167). 새 resident는 `eng.residents`에 더해 U22 `start_request`가 같이 0으로 만든다(E:1082,1086-1092). [추론: 밑줄 메서드(`_load_layer`·`_res`)를 부르지만 봉인 파일은 고치지 않는다]
- **프롬프트 MTP KV 채움**(v3:74-75): 청크 [p0, p0+n)마다 MTP 행 j ∈ [p0, min(p0+n, L−1))를 채운다. 입력 쌍 = (emb[j+1], hc39[j]), hc39는 prefill이 호스트로 받은 `hh`(E:1392). **emb 소스는 전역 이동**이다: `embed.rows(ids[p0+1 : p0+1+nm])`(청크 끝 행의 emb는 다음 청크의 첫 토큰, 선례 P4:134 `embed_out[p0+1:p0+1+n]`). 청크 안 `ids_pad` 행(E:1387)은 쓰지 않는다. U17 "T128"을 ⌈nm/128⌉회 → D2H → 호스트에서 [P,8192]로 이음(패딩 행 0, P4:128-141 선례) → 버킷 형상 `U2 → U8 → U9`(rope_off=1)만 돈다(KV·인덱서 키는 층 입력에만 의존 [추론], 선례 P4:160,181-182). 마지막 행 j = L−1은 (hc39[L−1], emb(g0))이라 첫 초안이다. 봉인 `Engine.prefill`은 `hh`를 버리고 로짓만 돌려주므로(E:1374-1402) 같은 청크 루프를 새 모듈에 복제한다(`hh` 보관; 현 `V2Model.prefill`은 봉인 `Engine.prefill`을 그대로 부르는 래퍼라 `hh`를 못 받는다, VM:98-102).
- **초안**(plan A, T=1, 행 j, v3:82,137): U17 "decode" → M_ATT_A → (희소만 U10 → R2) → U11a → M_ATT_B → U15(mtp_mixer) → U16 → D2H [1,V] → 호스트 pick(topk 64, VM:91-95와 같은 함수). 층 부분은 봉인 `Engine._merged_decode(40, h, Call("decode",1,j,1,False,ids,1), w)`를 새 모듈에서 직접 부른다. 봉인 가드 `l != S.MTP_LAYER`(E:1118; 뺀 이유는 기록에 없다 [미확인])는 `layer_forward`에만 있고 `_merged_decode` 본문은 `rope_off`를 이미 받는다(E:1176,1186-1187, 메모 키 E:1238). 희소 분기는 `c.p0 + 1 > 2051`(E:1192)이라 행 j의 가시 토큰 j+1로 본체 층과 같다. 비병합(`layer_forward(40)`, E:1112-1144)은 후퇴 경로다(고정 규칙 R1).
- **구멍 채움**(v3:76-79): 수락 라운드 끝에 행 p0(= hc39[p0], emb(d1))을 **U17 → M_ATT_A**로 채운다(M_ATT_A = [U2 U8 U9]라 v3의 "4호출"이 그룹 하나로 2 launch가 된다 [추론: E:1189 그룹 구성]). 순서는 채움(p0) → 초안(p0+1). 거절·n=1에는 구멍이 없다.
- **라운드 루프**(아래 의사코드). 먼저 **그림자**(초안만 계산·수락 집계, verify는 MTP 끔 경로), 그다음 **라이브**(초안이 verify 구동).
- **hc39 반출 R_last**(v3:131): V2 라운드의 마지막 층 출력 h [2,8192]를 라운드당 D2H 한 번 한다. 현 `V2Model.verify_round`는 h를 `logits_pair`에만 넘기고 돌려주지 않는다(VM:153-154). 새 서브클래스 `SpecModel.verify_round_h`가 `_layers`(VM:116-138)와 `logits_pair`(VE:837)를 그대로 부르고 h만 더 내려받는다. verify 연산은 바꾸지 않는다(R-M1).
- **EOS**: 수락 라운드에서 d1 = a0 = EOS이면 수락으로 센다(`commits.accepted`). 확정 토큰은 [d1]까지이고 a1과 그 뒤는 버린다. 요청이 끝나므로 구멍 채움·초안·MTP 행 계산을 하지 않는다(해당 호출 카운터 0). n=1 라운드의 a0 = EOS도 같다. G3·E2E는 EOS로 끝나는 요청에서 ON = OFF 확정 토큰열을 비교한다(OFF도 EOS 확정 직후 중단). **타이밍 팔 B는 EOS를 무시하고 고정 출력 토큰 수까지 계속한다**(DEC-089 §3, 팔 A와 같은 조건; S2-T).

```
prefill(ids): 청크마다 본체 → hh → MTP 행 채움(U17 T128 → 호스트 이음 → U2 U8 U9, rope_off=1) → 마지막 청크 logits → g0   [t_tok1 이전에 끝낸다: TTFT에 포함]
d ← draft(행 L−1, hc=hh[L−1], tok=g0)                                   # 첫 초안. TPOT 구간 안
loop (남은 토큰 > 0):
  n, regime = round_plan(p0, remaining)                                  # VH:94; n=1이면 d는 버린다(d1_dropped_plan), 그래도 아래 MTP 행은 계산한다
  r = verify_round_h(t0, d if n==2 else None, p0)                        # V2(u5v) 한 호출, r.h [2,8192] 호스트
  if r.committed_accept:  fill(행 p0, hc=r.h[0], tok=d1); row, hc, tok = p0+1, r.h[1], a1
  else:                   row, hc, tok = p0,   r.h[0], a0
  if 남은 토큰 > 0: d ← draft(row, hc, tok)                              # 요청이 끝나면 마지막 초안은 건너뜀
  t0 ← 마지막 확정 토큰; p0 ← r.p_next; EOS면 중단
불변식 I-M: 매 라운드 뒤 MTP KV 행 0..p_next−1이 채워져 있고, MTP tail 유효 접두어 = tail_k[: p_next%4], 완료 그룹 ck 행 g < p_next//4 (v3:67-69 R-M3의 MTP판)
```

### 1.2 제외 (이 조각 밖)
U5v·verify 변경, MTP T=2(v3 §9 레버 2), `U17_t_shard`(레버 3), 장치 argmax, B > 1, 샘플링(greedy 전용, v3:43), 4,608토큰 초과(DEC-082 인증 한도), 변형 s(변형 r 고정, P1 U4).

### 1.3 재사용과 신규
| 구분 | 내용 | 근거 |
|---|---|---|
| 재사용(코드) | V2Model·V2Engine·`round_plan`·GdnRoles·`commit`·U5v 경로·병합 그룹, `mtp_v2_shapes.enumerate_shapes_v2`·`compare`, 슬라이스 1의 g3/short4/e3 하네스 구조 | VM:140-169, VH:94,155, VE:787, `mtp_v2_shapes.py` |
| 재사용(봉인 프로그램) | `M_ATT_A "decode"`, `U11a "decode~cs"`, `U10`·`R2 "decode"`, `U12 "decode~cs"`(conform `_arg`), `M_ATT_B "decode"`, `U15`·`U16 "decode"`, 프리필 `U2`·`U8`·`U9 "P256/P1024/P2048"`. 가중치·KV 세트만 MTP 것 | E:1189-1210, E:1277,1289, E:1366-1371, ST:22(BUCKETS) |
| **신규 형상** | **`U17 "T128"`**(SU:202-230 `build_u17` T=128, `token_sharded(128)` 거짓, SU:129-130 → 복제 T<129). 새 단위 모듈 `kernels/mtp_units.py`(선례 `v2_units.py`)에 형상 이름과 `make_inputs`만 둔다. 커널 코드는 그대로 | v3:75, SU:1244-1250(U17 스펙은 `_DECODE` 한 형상만) |
| **서빙 캐시에 처음 들어가는 봉인 형상** | `U17 "decode"`(엔진 서빙 경로에 MTP가 없었다, E:20; P4 때 컴파일은 task103 캐시였고 서버에 남아 있지 않다 CF §5) | [추론] |
| 신규 호스트·엔진 코드(새 모듈, 이름 잠정) | `engine/mtp_s2_engine.py`(MTP 적재·`prefill_hh`·`mtp_fill_prompt`·`mtp_row`·`mtp_fill_row`), `engine/mtp_s2_host.py`(순수 호스트 계획 `mtp_prompt_plan(L)`, `mtp_round_rows(...)`), `engine/mtp_s2_model.py`(`SpecModel(V2Model)`: `verify_round_h`·라운드 루프·그림자), `kernels/mtp_units.py`, 하네스 `g1_mtp*.py`·`g2_mtp_*.py`·`p4_mtp_logits.py`·`s2_shadow.py`·`g3_mtp_live.py`·`mtp_bench.py`·`s2_stats.py`·`run_*.sh` | 봉인 `engine.py` 밖(v3:84, DEC-143) |

### 1.4 MTP 경로 호출 형상 전수 (KN-025, FAIL-031)
| # | 호출 | 형상 | 호출부 근거 | 상태 |
|---|---|---|---|---|
| F1 | 임베딩 행 emb(토큰): 전역 이동 `ids[p0+1 : p0+1+nm]`(경계 행은 다음 청크 첫 토큰, P4:134) | 호스트 pread, 프로그램 없음 | `embed.rows`, E:1411 형태(청크 안 E:1387 행은 쓰지 않음) | 재사용 |
| F2 | U17 | **T128**(⌈nm/128⌉회, 마지막은 0 패딩) | 신규. 형태는 E:1362 | **신규** |
| F3 | 호스트 D2H·이음·패딩 [P,8192] | — | E:1388-1392, P4:128-141 | 신규 코드 |
| F4 | U2 | P256·P1024·P2048(청크 계획 `plan_chunks`, ST:71) | E:1127 형태, MTP `w["hc_attn"]` | 재사용 |
| F5 | U8 | 같은 P, `rope_off=1`: pos3 = p0+1+ar, kv slot = p0+ar+1 (`ar<nm`) | E:1275-1277 | 재사용 |
| F6 | U9 | 같은 P, `host_indices(p0, nm, P)`, rope_q/g 오프셋 1 | E:1283,1287-1290 | 재사용 |
| D1 | emb(tok) | 호스트 | E:1411 | 재사용 |
| D2 | U17 | decode(T=1) | E:1362 | 봉인 형상, 서빙 캐시엔 처음 |
| D3 | M_ATT_A 그룹 | decode | E:1189-1190 | 재사용 |
| D3s | U10, R2 | decode(희소 j+1 > 2051만) | E:1195-1197 | 재사용 |
| D4 | U11a | decode~cs(밀집 `dense_gather_index(j+1)` E:1202, 희소 마스크) | E:1198,1205 | 재사용 |
| D5 | U12 conform `_arg(1)` | decode~cs | E:1206-1208 | 재사용 |
| D6 | M_ATT_B 그룹 | decode | E:1209-1210 | 재사용 |
| D7 | U15 + `mtp_mixer` resident | decode | E:1369 형태 | 프로그램 재사용, 가중치 신규 |
| D8 | U16 | decode, D2H [1,V], 호스트 topk 64 | E:1370-1371, VM:91-95 | 재사용 |
| H1 | 구멍 채움 U17 → M_ATT_A | decode | D2·D3과 같음 | 재사용 |
| V | V2(u5v) verify + R_last | 조각 1b의 41형상 | `out/short4_runs/u5v/short4.json` `shapes` enumerated=compiled=41 | 재사용 |
- 예상 launch(밀집/희소): 초안 6/8, 구멍 채움 2, 라운드당 R_last D2H 1. 실제로 센 `Kern.calls` 증분과 대조한다(G3). 설계 v3의 구멍 채움 4 launch(v3:79)와 달리 그룹으로 2다 [추론].
- **새로 컴파일될 것**: F2 `U17:T128`, D2 `U17:decode`. 나머지는 봉인 프로그램이다(서빙 캐시 `t170/fc_b`·`t172/fc/e3`에 이미 있을 수 있으나 `decode` 어텐션 군이 e3 캐시에 있는지는 [미확인] — 해시 폴더라 형상명을 읽을 수 없다, CF §5). 없으면 cold 컴파일이고 단위 job 벽시간 0.4~1.0분(`out/g2_status.tsv`: U10 24 s, M_ATT_A 33 s, M_ATT_B 40 s, U11a 57 s)이다.

## 2. 게이트 (순서 고정, 앞 게이트 산출물 없이 다음 게이트를 내지 않는다)
### S2-0 사전 고정
`rec gap-check`(위), PREREG_slice2.md sha, 단계별 파일 목록, `levers.json` schema 3 plan(`levers.py check` rc 0, 선례 P1 §6-2), `out/predict_slice2.json`(S2-T 절의 예측), STATUS 초기화(`preflight.py`), 타이밍 순서 줄·상수는 S2-T 절에서 이 파일 안에 고정한다. 단계 파일 목록: stage1 = 호스트 계획·G1 스크립트·판정기·`inputs_mtp.json`, stage2 = `mtp_units.py`·G2 러너·엔진 모듈, stage3 = P4 스크립트, stage4 = 그림자·G3·short4·E2E 스크립트, stage5 = `mtp_bench.py`·`s2_stats.py`·`run_s2_pair.sh`. 각 목록은 그 파일을 쓰는 첫 실행 전에 고정한다.

### S2-G1 CPU 시뮬레이션 `out/g1_mtp.json`
서버 CPU `--npu none --rss-cap 24G`(선례 `t172_g1_full` 64 min, `t172_g1_faults` 32 min). 기준은 세 가지다: **H** = golden_v1 `mtp.pt`(HF 전체 시퀀스 MTP 순전파, 독립 구현: block_out·mlp_out·hc_out·mixed·라우터·인덱서·top-64 로짓, `golden/p2_3_noise_mtp.py` 머리말; 입력 hc39·emb는 `final.pt`·`embed_out`), **I** = 청크·행 계획의 독립 열거(`g1_index_ref.py` 방식, 새 함수는 `mtp_s2_host`와 코드를 공유하지 않는다, KN-002), **S** = "같은 시뮬레이터에서 MTP 행을 T=1(`Engine.layer_forward(40, Call("decode",1,j,1,False,ids,1))`, 비병합)로 한 행씩 순서대로 돌린 경로". S는 상태 바이트 규칙에만 쓴다(독립 구현은 아니다).
| 검사 | 사례 | 기준 | 통과 |
|---|---|---|---|
| a 계획 전수 | `mtp_prompt_plan(L)`(채움 행·청크 경계), `mtp_round_rows(p0, n, accept)`(채움·초안 행, hc 행 번호, 임베딩 토큰 출처). L ∈ {1,2,3,5,127,128,129,255,256,257,1023,1024,1025,2047,2048,2049,2050,4096,4608}, p0 0…4,607 × n 1·2 × 수락·거절 | I | 오차 0. 마지막 청크 실제 1행이면 채움 0행, 채움 행 수 합 = L−1 |
| b 프롬프트 채움 | U17 T128 이음 + U2 U8 U9 P-버킷(시뮬레이터) 뒤 MTP 상태 | S(U17 한 행씩 + 전체 층 프리필) | KV 슬롯 1..L−1·tail 접두어·완료 ck 행 바이트 동일, 아니면 `rel_l2 ≤ 0.02996`·`rel_max_loose ≤ 0.0615`(TOLM block_out 문턱) 폴백 기록 |
| c 초안 수치 | 밀집 S0 p0 96..99(r0 0..3), 희소 L0 p0 2100..2103·4096..4099, 경계 L0 2040…2053 행 | H(주입 모드: 골든 라우팅·인덱서 선택 주입) | TOLM `p4_mtp_layer.thresholds`: block_out 0.02996/0.06153, mlp_out 0.06291/0.12636, hc_out 0.04757/0.08153, mixed 0.04950/0.05051(rel_l2/rel_max_loose, TOLM `p4_mtp_layer`) |
| d 초안 선택 | 같은 행, 장치 라우팅·선택(무주입) | H | 라우터 띠 0.0625·인덱서 δ 0.12·밀집 선택 정확(TOLM `selection_rules_inherited`). 로짓: 골든 MTP 마진 > m_mtp(0.565625)인 행의 argmax = 골든 argmax 100 %(TOLM `p4_mtp_logits.rule_a`) |
| e 라운드열 상태(R-M3, MTP판) | r0 0..3 × {수락(구멍 채움), 거절(틀린 토큰 = 골든 2위, P1 §1 규약), n=1(경계·상한)} × 밀집·희소, 거절·수락 뒤 확정 토큰 ≥ 8개(그룹 완료 ≥ 2회). 입력 = 골든 hc39·토큰 | S(행을 순서대로, 구멍 없이) | 라운드마다 I-M: KV 슬롯 1..p_next, tail 접두어, 완료 ck 행 바이트 동일. **병합 대 비병합 바이트 동일은 시뮬레이터에서만 성립한다**(같은 CPU 커널 본문이라 폴백 없음). NPU에서는 보장이 아니며 `g2_mtp_draft`가 판정한다. S의 행 입력(hc 행·토큰)은 확정 위치 목록에서 직접 열거하고 `mtp_round_rows`를 부르지 않는다 |
| f 순서·소스 | 채움→초안 순서, 수락 뒤 초안의 hc 행 = r.h[1], 거절 뒤 = r.h[0], 임베딩 토큰 = a1/a0 | H·I | 오차 0(c·d·e와 함께) |
| g 믹서 | MTP 믹서 가중치 vs 본체 믹서 가중치로 같은 `mixed` 계산 | H | MTP 믹서는 `mixed` 문턱 통과, 본체 믹서 대체는 규칙 (a)에서 불합격해야 함(TOLM `rule_c`) |
| h EOS·종료 | 수락 라운드 a0 = EOS(밀집·희소), n=1 라운드 a0 = EOS | S(OFF) | 확정 토큰열이 EOS에서 끝, 이후 채움·초안·MTP 행 호출 0, a1 폐기, 카운터 `mtp_eos_stops` 실측 |
| i rope 구조 계수 | 모든 MTP 호출(프롬프트 채움·초안·구멍 채움) | 독립 재계산 | 아래 "rope 구조 계수" 통과 규칙 |
- **결함 주입(R-M4 MTP판, 각 결함을 잡는 검사를 기록, 못 잡으면 규칙 재정의, 선례 P1 §1·DEC-090 R-B4)**: ① rope_off=0 균일 ② RoPE Q·K 오프셋 불일치(`rope_mixed`) ③ KV 한 칸 밀림 ④ 본체 믹서 오용 ⑤ 구멍 채움 생략 ⑥ 채움·초안 순서 뒤바꿈 ⑦ (emb[j], hc39[j]) 짝 밀림(양 방향) ⑧ 수락 뒤 초안이 hc 행 0 사용 ⑨ 거절 뒤 초안이 d1 임베딩 사용 ⑩ T128 이음 순서 뒤바뀜(블록 순서 swap) ⑪ T128 패딩 행 누출(마지막 블록의 0 패딩 행이 실제 행으로 들어감).
  - 예상 포착: ③·④·⑦ → c·d 텐서/마진 규칙(DEC-144: 짝 결함 수락 −0.67…−0.77, 본체 믹서 −0.082), ⑧·⑨ → e·f(hc 행·토큰 소스 규칙, 텐서만으로는 분리 보장 없음 [추론]), ⑩·⑪ → a·b(채움 행 계획·프롬프트 채움 바이트), ⑤ → e의 KV 슬롯 p0+1 바이트(DEC-144 `not_separable.hole_row`: 텐서·마진·수락으로는 일관되게 안 잡힌다, 구조 검사 몫), ⑥ → d 로짓과, r0=2에서 `ck` 행(행 p0+1이 먼저면 그룹 완료 때 tail에 행 p0의 키가 없다) [추론], ①·② → DEC-144 `not_separable`(균일 오프셋은 RoPE에서 무효, ②는 문턱 1.05배로 얇다)이므로 **rope 구조 계수**로 잡는다(시뮬레이터 G1 i, NPU `g2_mtp_draft`·G3에서도 같은 계수). 모든 MTP 호출(프롬프트 채움 U8/U9, 초안, 구멍 채움)에서 `K("U8")` 인자 5(pos3)와 `K("U9")` 인자 4·5(rope_q, rope_g)의 실제 값을 호출 래퍼로 기록하고(E:1275,1287-1288) `Call.rope_off`를 단언한다. 카운터: `mtp_calls_checked`(검사한 MTP 호출 수, 같은 단계 `Kern.calls` 증분과 같아야 함), `mtp_rope_off_bad`(rope_off ≠ 1 횟수), `mtp_rope_operand_mismatch`(독립 재계산과 다른 호출 수). 독립 재계산은 판정기가 엔진 `_rv_rows`·`_rv_at`을 부르지 않고 직접 만든다: pos3 = (j+1+arange(T)).clamp(max=RE−1) int32 [3,T], rope_q = HF cos/sin(`bv.hf_rope`)에서 `rope_val_from_cos_sin`으로 위치 j+1+ar 행, rope_g = 위치 (j//4 + arange(wg))·4 + 1 행. **통과**: `mtp_rope_off_bad` = 0, `mtp_rope_operand_mismatch` = 0, `mtp_calls_checked` > 0이고 호출 수와 같음. 결함 ①은 두 불량 카운터 모두 > 0, ②(Q 쪽만 오프셋 0)는 불일치 > 0이어야 한다(못 잡으면 규칙 재정의).
- 산출물에는 완료 상태 문자열과 사례별 실측값, 입력·골든·tol sha를 넣고 판정기는 둘 다 검사한다(FAIL-021, FAIL-079/080: 모든 상태에 도달 가능함을 `--selftest`로 보인다).
- 시뮬레이터 PASS는 NPU 근거가 아니다(KN-002, KN-006).

### S2-G2 (P3) 단위·엔진 직결 격리 NPU cold+hot
단위당 job, 빈 격리 캐시 `/root/ksh/cache/t172/fc/iso/s2_<이름>`, `--rss-cap 24G`, `--timeout 15m`, `PYTHONUNBUFFERED=1 FURIOSA_TORCH_PROFILE=warn`, 플러시 카운터를 먼저 센다(KN-001; 봉인에는 없음, P1 §2에 따라 "캐시 파일 수 불변 + `--ensure` 재실행"으로만 미스 0을 주장). 엔진 호출 형상 그대로 부르는 형태가 단위만의 PASS보다 우선한다(FAIL-101).
| job | 내용 | 통과 |
|---|---|---|
| `g2_U17_decode` | U17 "decode", MTP0 가중치, 골든 쌍(`make_inputs_u17` SU:1010-1037) | 컴파일 실패 0, cold = hot 바이트, 유한. u17_out은 기록 전용(TOLM `record_only.u17_out`: rel_l2 0.00581) |
| `g2_U17_T128` | U17 "T128", 골든 연속 128행 | 위와 같음 + 행 i가 U17 "decode"의 같은 입력 행과 비교: 바이트 동일 또는 **등록 TOL 키**(SU:1246 U17 스펙 `tol_keys` = `p3_op`/`rmsnorm_linear_bf16_small_ops`/`rule`, TOL 파일 `handoff/serving/task103/out/tol_qwen4_35b_a3b_fp8.json`) 값 이내. 값은 stage2 고정 때 그 파일에서 읽어 목록에 적는다. 기록 전용 값(TOLM `record_only.u17_out` 0.00581)은 판정에 쓰지 않는다 |
| `g2_U15_decode_mtp` | U15 "decode", MTP 믹서 가중치, 골든 mtp.pt `mixed` | TOLM `mixed` 0.04950/0.05051, cold = hot, 유한 |
| `g2_mtp_fill` | 엔진 직결: S0[:256] P256, M0 P1024, L0 P2048 + P256 꼬리(희소 구간 포함)의 프롬프트 채움(F2-F6) 뒤 MTP 상태를 같은 프로세스의 봉인 경로(U17 한 행씩 + `layer_forward(40, prefill)`, P4:130-134,181-182)와 비교 | S2-G1 b 규칙. 바이트 동일이면 **PASS**. 폴백(rel_l2 ≤ 0.02996, rel_max_loose ≤ 0.0615 = TOLM block_out 문턱)에 들면 **PROVISIONAL_PASS**(잠정): P4는 PASS·PROVISIONAL_PASS 둘 다에서 시작할 수 있다. **P4 팔 B 뒤 재판정**: 팔 B 규칙 (a)·(d)가 통과하면 PASS로 확정, 아니면 `g2_mtp_fill`을 FAIL로 되돌리고 P4 이후 결과를 무효로 한다(교착 없음) |
| `g2_mtp_draft` | 엔진 직결(병합 `_merged_decode(40,…)`), 밀집(S0 p0 96..99)·희소(L0 2100..2103, 4096..4099)·경계. 같은 상태에서 비병합 `layer_forward(40)`과 한 프로세스 안 비교. U17 출력을 장치에 둔 채 M_ATT_A에 넘기는 체인과 호스트 왕복 체인 둘 다. 구멍 채움 체인(U17 → M_ATT_A) 단독 | 골든 TOLM 문턱(주입), 병합 대 비병합 `hc_out` 바이트 동일 — 불일치 시 TOLM 문턱 안이면 기록 + 고정 규칙 R1의 비병합 후퇴, cold = hot, 새 캐시 파일 hot 0, `FURIOSA_TORCH_LOG=trace` 별도 프로세스 CPU fallback 0(+ 양성 대조 1건, 신규 형상 `U17:T128` 필수), `window_nonzero_overwrites`류 구조 카운터(rope_off 계수) |
- 순서: U17 decode → U17 T128 → U15 mtp → `g2_mtp_fill` → `g2_mtp_draft`. [미확인] 장치 체인 U17 → M_ATT_A의 레이아웃 conform(U17 출력은 broadcast 형상, SU:205-226): 안 맞으면 호스트 왕복(+D2H·H2D 2회, 비용 [추론] 0.1 ms 미만)으로 후퇴하고 기록한다.
- 형상 이름: `T128`은 `mtp_units.py`가 등록한다. MTP 초안·채움은 봉인 "decode" 이름으로 부르므로 `~cs` 사이트 매핑(E:63-64,78-85)은 봉인 규칙 그대로 적용된다 [추론]. `v2_shape` 같은 새 이름 매핑은 필요 없다.

### S2-P4 `out/p4_mtp_logits.json`
- 두 팔(둘 다 DEC-144 TOLM `p4_mtp_logits`): **A(순차)** S0·S7·M0·L0 전 행(5,560행, TOLM `rows`)을 `mtp_row` T=1로 0행부터 차례로(구멍 없음) → U15(mtp_mixer) → U16 → 호스트 argmax. **B(브리지, 고정 사례 집합)** 접두어를 프롬프트 채움 경로로 채우고 나머지 행을 T=1 초안으로 판정하는 합성 경로다. 접두어는 **청크 정렬**이어야 한다(`plan_chunks`가 낸 모든 청크가 가득 참 n = P, ST:22 버킷·ST:71). 사례(모두 L0, 4,608행): **B1** 접두어 1,024행(P1024 한 청크) → 디코드 행 1,024..2,199(밀집 1,027행 + 희소 149행). **B2** 접두어 2,048행(P2048 한 청크) → 행 2,048..2,199(밀집 3행 + 희소 149행). **B3** 접두어 4,096행(P2048 두 청크) → 행 4,096..4,606(희소 511행). **B4** 접두어 3,840행은 `plan_chunks(3840)`가 가득 찬 청크만 낼 때만 넣는다(S2-G1 a에서 확인, 아니면 제외하고 그 사실을 기록). 접두어가 청크 정렬이 아니면 그 사례는 넣지 않는다.
- **규칙 (a)**: 골든 MTP 마진 > m_mtp = 0.565625인 행(A 팔 4,506/5,560 = 0.810, TOLM `rows_margin_gt_m`)의 NPU MTP argmax = 골든 argmax 100 %. **공허 방지·팔 B 통과 규칙**: 판정 행(브리지 뒤 디코드 행) 최소 수는 밀집 ≥ 1,000, 희소 ≥ 500이고(B1·B3로 충족), 각 영역에서 골든 마진 > m_mtp인 행이 그 영역 판정 행의 절반 이상이어야 한다(TOLM `non_vacuous` 승계, 모자라면 사례 추가). (a)를 **밀집·희소 따로** 100 % 요구한다(한 행이라도 틀리면 FAIL). (d) **민감도 대조**: 같은 job에서 브리지 채움에 KV 한 칸 밀림 결함(결함 ③)을 넣은 B1·B3가 (a) 또는 접두어 직후 8행의 텐서 문턱(주입 모드)에서 **불합격해야** 한다. 불합격하지 않으면 사례 집합이 브리지를 보지 못하는 공허로 보고 팔 B를 INVALID로 한다. **(b)** 전부 유한, cold = hot 바이트, 컴파일 실패 0. **(c)** 본체 믹서 가중치로 U15 resident만 바꾼 실행이 (a)에서 불합격해야 한다(TOLM `rule_c`, NPU 같은 job 안, 비용은 로짓 5,560행뿐 [추론]).
- 기록만: argmax 일치율, 팔 A·B 차, 텐서(block_out·mlp_out·hc_out·mixed)는 주입 모드 별도 사례로 TOLM 문턱 판정, teacher-forced 수락률 대 CPU. 결과 파일에 `tol_sha256`(fb8eba65…)를 적는다(DEC-144 Follow-up). 고정 뒤 문턱을 NPU 결과로 완화하지 않는다.

### S2-SH 그림자 (초안만, verify는 MTP 끔) `out/s2_shadow.json`
- verify는 V2 n=1(매 라운드 `verify_round_h(t, None, p0)`, MTP 끔과 같은 프로그램)이고 매 확정 위치마다 MTP 행을 **구멍 없이** 순서대로 돌려 초안을 만든다. 수락 집계: 초안 d(행 j)가 다음 위치의 V2 pick과 같은가(CPU `accept[m] = mtp_top[m] == main_top[m+1]`와 같은 정의, `mtp_accept_tf.py` 머리말).
- 두 소스: **forced**(저장된 대화 글 14개의 토큰열 `chat_gen_r1`, 생성 구간 3,378행, 행별 CPU 비교 가능: `mtp_accept_tf_chat_r1.json` `sequences[*].main_top1/mtp_top1`) / **free**(V2 자기 greedy, 같은 14 프롬프트 256토큰 + 밀집 S0d·희소 L0s 시나리오 각 128토큰). 각 소스 cold+hot 한 프로세스.
- **통과 규칙**: (i) 비유한 0, 컴파일 실패 0, cold = hot 토큰·초안 동일 (ii) **R-M5 가드**: forced 풀링 생성 구간 수락률 ≥ 0.779(= 0.829 − 0.05, v3:234 + TOLM `accept_guard.survey_threshold` 0.05). 미달이면 중단하고 조사 순서 `rope_off` 계수 → MTP 믹서 → KV 채움 정렬 → hc39 소스(v3:234 조사 목록) (iii) 행별 NPU MTP argmax vs CPU `mtp_top1`: 일치율·불일치 행의 NPU 마진 기록(판정 아님). 시퀀스별 |Δ| 최대를 TOLM `accept_guard.noise_per_input_abs_diff_max` 0.0315와 나란히 적는다(기록) (iv) 초안 1회 벽시간(D2H·pick 포함, 호스트 `perf_counter_ns`) 평균 ≤ 5.0 ms(임계는 BANDS 예산 10.27 ms = T* 26.3248 − RW_B 16.054의 약 절반 [추론]); 미달은 FAIL이 아닌 INCONCLUSIVE로 두고 조사 후 지휘가 결정한다. 기록: V2 n=1 라운드 간격(ITL_V2n1)도 같이 낸다(MTP 끔 V2 대 봉인 T=1, 참고).
- 예상 [추론, 판정 아님]: forced 수락률 0.80~0.85(CPU 0.829 ± 시퀀스 노이즈 0.0315), 초안 벽시간 1.5~2.5 ms(v3:137, CF §6).

### S2-G3 라이브 1요청 단위 `out/g3_mtp_live.json`
`g3_verify.py`(docstring 참조)와 같은 형태: 한 프로세스에서 cold+hot, 같은 V2 프로그램 안에서 ON(라이브) 대 OFF(V2 n=1). 프롬프트 S0d(S0[:128] 밀집), L0s(L0[:2048], 디코드 중 2051 통과), L0b(L0[:2040] 경계 + 희소 n=2), 요청당 ≥ 64라운드 자연 실행 + 사례 주입. 주입: **강제 거절**(초안을 OFF 2순위 토큰으로 바꿈) r0 0..3 × 밀집·희소 — 거절 뒤 확정 토큰 ≥ 8개(P1 §1, g3 관례), **강제 수락**(초안 = OFF 다음 토큰)으로 구멍 채움이 r0 0..3 × 밀집·희소 각 ≥ 1회가 되게 한다(자연 수락이 모자라면 주입으로 채운다). **EOS 주입**: 수락 라운드의 a0 = EOS와 n=1 라운드의 a0 = EOS를 밀집·희소 각 ≥ 1건(ON·OFF 양 팔 같은 위치에 pick 덮어쓰기 후크). 확정 토큰열이 EOS에서 끝나고 그 뒤 토큰·구멍 채움·초안 호출이 0이어야 한다.
| 규칙 | 기준 | 통과 |
|---|---|---|
| R-M1a 토큰 | ON 확정 토큰 = OFF 같은 위치 토큰 | 전수 일치(위반 시 "MTP 켬 = greedy 동일" 주장 불가, v3:236) |
| R-M1b 바이트 | 확정 행 f32 로짓 바이트 = OFF 같은 위치 행. 행 0·행 1 따로 기록, 불합격 위치의 행 번호 기록(v3:146) | 일치. 이 규칙의 판정 지위는 `g3_verify.py` docstring "R-M1b"를 그대로 승계 |
| R-M3 본체 | 거절 직후 본체 40층 상태 목록 = OFF(t0까지 n=1) | 바이트(PREREG_slice1_DEV1 폴백 승계) |
| **R-M3 MTP** | 선택 라운드 뒤(강제 거절 직후, r0별 첫 강제 수락 직후, 사례 끝) MTP 상태 KV 슬롯 1..p_next·tail 접두어·완료 ck 행 = **같은 ON 실행이 기록한 (hc39 행, 확정 토큰)으로 같은 그룹 프로그램을 구멍 없이 순서대로 다시 돈 요청**(프롬프트 행은 같은 브리지 경로). 재실행의 행 → (hc 행, 토큰) 열거는 **확정 위치 목록(위치별 hc 표와 확정 토큰열)에서 직접 만들고** `mtp_round_rows`·라이브 라운드 계획을 부르지 않는다(라이브 코드와 공유하지 않는다) | 바이트 동일. 같은 프로그램·같은 입력이라 폴백 없음. 틀리면 구멍 채움 또는 순서 결함 |
| 수락 카운터 | `commits.accepted/rejected` = 기록의 수락·거절 라운드 수, `mtp_fill_rows`(r0별·밀집/희소별) ≥ 1, `mtp_draft_rows` = 확정 위치 수 − 건너뜀 | 실측 일치 |
| MTP 구조 | 모든 `Call.rope_off` = 1, 비유한 초안 행 0, 초안 행 번호 = p_next−1 | 실측 |
| 형상·hot | `mtp_s2_shapes`(= `enumerate_shapes_v2` 확장) = `Kern.ok > 0` 쌍, hot 캐시 파일 +0, hot에서 첫 호출 0·새 operand 서명 0 | KN-025 |
- 합성 확인: 위 결함 ⑤⑥⑧⑨를 엔진에 켜고(라이브 경로 결함 모드) 같은 사례로 돌려 G3 판정기가 각각 잡는지 CPU `--dry-cpu`(선례 `g3_verify.py --dry-cpu`, FAIL-036)로 한 번 보인다. NPU 실행은 결함 없는 경로만 낸다.
- 봉인 T=1 대비 토큰은 기록만 한다(V2 경로는 봉인과 몇 토큰 뒤 갈린다: S0d 3번째, L0s 22번째, L0b 30토큰까지 같음, TASK-172 중간 결과 노트:34).

### S2-E 형상 전수 + 4라운드 단축 실행 + E2E
1. **형상 전수**(KN-025, FAIL-031): `mtp_s2_shapes.enumerate_shapes_v2_mtp`가 1.4절 표를 코드에서 열거하고(밀집·희소·경계, n=1·2, P256/P1024/P2048 채움, T128 호출 수) `Kern.ok>0` 쌍과 같음을 `compare`로 대조한다. 조각 1b의 41개에 더해지는 쌍 목록을 표로 남긴다.
2. **단축 실행**(`run_short4.sh` 형태): 프롬프트 A0(1,024 밀집)·B0(4,096 희소)마다 봉인 버킷 prefill + MTP 채움 + 라이브 4라운드(자연 수락 1 이상 + 강제 거절 1), 요청 사이 상태 초기화. 통과: rc 0, 컴파일 실패 0, RSS < 24 GiB(조각 1b 실측 hwm 11.9 GiB, `short4_runs/u5v/short4.json` `rss_hwm_gib`; MTP 층 적재 증가분 [미확인]), 카운터 실측. 시드 캐시를 쓰면 새 컴파일은 U17 두 형상과 미존재 `decode` 군뿐이다.
3. **E2E 정확성·수락률**(R-M5): 대화 글 14개 × 256토큰 라이브(밀집) + 희소 B0·B1(4K) 256토큰 + L0 파생 입력(앞 2,040토큰 prefill → 2051 통과) + 밀집 1K A0. 판정: (i) 각 요청 ON = OFF(같은 V2) 토큰 동일(R-M1) (ii) 컴파일 실패 0·hot 새 캐시 0·비유한 0 (iii) **라이브 수락률** ≥ 0.779(대화 14개 풀링) 그리고 |a_live − a_shadow(free)| ≤ 0.05(같은 프롬프트라 같은 행 집합, 차는 hc39 행 위치 비트 차 + 구멍 채움 결함의 신호 [추론]) (iv) 희소 구간 "거절 뒤 그룹 완료 ≥ 2회"인 거절이 r0별 ≥ 1건(모자라면 강제 거절 run을 더하고 그 run은 수락률 집계에서 뺀다, v3:159). 밀집·희소 수락률과 라운드 수를 따로 낸다(v3:150). 불합격 시 위치 행 번호와 함께 기록.
4. 산출물: `out/short4_runs/mtp/short4.json`, `out/e2e_mtp/{bench.jsonl,summary.json}`.

### S2-T 타이밍 `out/s2_pair/stats.json` — 프로세스 분리 짝 대조(E3와 같은 형태)
**선행**: 위 전 게이트 PASS, `longjob_check.py` rc 0(벽시간 검사 두 번, FAIL-067/069), 파일 sha stage5 고정.

**팔**: A = 봉인 `serve_bench --engine b1`(TASK-170 (b)·E3 팔 A 인수 그대로: 코드 `task108/code_s2`, 캐시 `/root/ksh/cache/t170/fc_b`, on14, `--out-len 128 --n-req 20(+웜업 1)`, 샘플러 끔, `--ensure`, nice 10, 4 스레드, AD §1). B = `mtp_bench.py`(라이브 MTP, `SpecModel`, variant r·merged·u5v, 같은 입력·길이·요청 수, 자기 캐시 `/root/ksh/cache/t172/fc/s2`, `--ensure`). 한 프로세스 = 한 팔 = 한 셀.
**셀**: 1차 **A0@1**(밀집 1K), 기록 **B0@1**(희소 4K, E3와 같음), 기록 **chat-14**(대화 글 14개, 출력 256토큰 고정, 입력 `inputs_chat.json` = `chat_gen_r1/gen/seqs.json`의 프롬프트 토큰, 고정 규칙 R2). 블록 하나는 A0 쌍 → B0 쌍 → chat-14 쌍(프로세스 6개) 순이다. **EOS 규칙**: 두 팔 모두 EOS를 무시하고 셀의 고정 출력 토큰 수(A0·B0 128, chat-14 256)까지 생성한다(DEC-089 §3, 팔 A는 `--out-len` 고정). 기록 셀은 판정 상태를 바꾸지 않는다.
**블록**: 12, 서버 단독(`--exclusive`), 팔 순서 균형 6:6·반 3:3, **새 seed**로 만든 줄(E3 생성기와 같은 코드, 내가 실행해 얻은 값):
```
ORDER_S2_12:       BA AB AB AB BA BA AB AB AB BA BA BA        # random.Random(1722), 반마다 3 AB + 3 BA 셔플
ORDER_S2_12_RERUN: BA BA AB AB BA AB BA AB AB AB BA BA        # random.Random(2722)
```
**정확성 검증 전제**: 라이브 B가 자유 실행하므로 토큰이 봉인 팔과 같을 필요는 없다(V2 경로 차이, TASK-172 중간 결과 노트:34). 대신 사전 단계 `MODE=off_ref`(V2 n=1, 같은 셀·같은 프롬프트, 토큰 저장 `out/s2_off_tokens.json`)를 만들고 팔 B의 **모든 요청 토큰이 이 파일과 같아야** 유효하다(R-M1). 봉인 greedy(`out/e3_greedy.json`)와의 첫 갈림 위치는 기록만.

**프로세스 값(DEC-089:32,68)**: 요청별 TPOT_i = (t_tokN − t_tok1)/(N−1), N = 확정 토큰 수(out-len 128), 프로세스 값 = 요청 TPOT_i 중앙값. 확정 토큰의 시각은 그 토큰이 호스트 정수가 된 시각(두 토큰 라운드는 같은 시각). t_tok1 = g0가 호스트 정수가 된 시각이고 MTP 프롬프트 채움은 그 전에 끝난다(TTFT에 포함), 첫 초안은 TPOT 창 안에 둔다. 팔 A는 `serve_bench`의 `tpot_med_ms`(BS `arms.A:A0@1.tpot_med_ms`)를 그대로 쓴다.
**1차 추정량**: 블록 k의 $S_k = TPOT_{A,k}/TPOT_{B,k}$. $\bar{s} = \overline{\ln S_k}$, $s_{\ln}$ = 표준편차(n−1), 점추정 $\hat S = e^{\bar s}$, 단측 95 % 하한 $L = \exp(\bar s - t_{0.95,11}\,s_{\ln}/\sqrt{12})$, $t_{0.95,11} = 1.796$.
- **GO**: $L \ge 1.15$. **MISS**: $\hat S < 1.15$. **STRADDLE**: $\hat S \ge 1.15 > L$ → 독립 재현 1회(새 job·새 이름·`ORDER_S2_12_RERUN`), 재현값이 대표(KN-034, 평균 금지), 재현에서 다시 STRADDLE이면 MISS. 첫 run의 원값 $s_{\ln} > 0.15$(상대 15 %, 아래 예상 0.063의 약 2.4배)이면 결과와 무관하게 재현 1회(KN-044 "사전 기준 초과 시 1회 확장" 대응).
- DEC-143의 "독립 job 재현 1회"를 지키기 위해 GO와 STRADDLE이면 재현 run을 반드시 낸다. 첫 run이 MISS면 재현 없이 중단하고 보고한다(고정 규칙 R3).
- 병기(판정 밖): 같은 블록 짝차 $TPOT_B - TPOT_A$ 평균과 t 95 % CI(DEC-089:70 형식, 상한 < 0이어야 TPOT 개선 문구 가능, `PREREG`에 사전 지정한 1차 셀·지표만 개선을 주장 DEC-089:68), 출력 tok/s = 1/TPOT, **수락률 분해**: 팔 B의 n=2 라운드를 수락·거절로 나눠 평균 라운드 시간 $R_{acc}$, $R_{rej}$를 실제로 세어(라운드별 기록) $\hat S(a) = (1+a)\,\overline{TPOT_A}/\big(aR_{acc} + (1-a)R_{rej}\big)$를 $a$ = 셀 실측 수락률과 $a$ = 0.829에서 계산한다(수락률이 낮은 셀의 한계 대 CPU 대표값 외삽을 분리하기 위함; 판정에는 쓰지 않는다). 라운드 형 부등식(acceptance 무관): $\overline{R_L}/\overline{ITL_A} \le 1.590435$(BANDS 문턱, $R_L$ = 팔 B 평균 n=2 라운드 간격)도 병기.
- **가드**: TTFT(C=1) 짝차 평균 ≤ +15 % × $\overline{TTFT_A}$(약 +49 ms, BS `ttft_med_ms.mean` 325.7 ms). 초과 시 GO여도 가드 위반을 결과 첫 줄에 쓴다. B0는 기록만.
- **유효 조건**(AD §3 승계 + MTP): rc 0, `--ensure`, 요청 수 계획과 같음, 캐시 파일 수 불변·새 컴파일 실패 0, 엔진 예외 0, 비유한 행 0, 모든 요청의 토큰 = `off_ref`, `commits.accepted` = 기록의 수락 라운드 수, 초안 행 수 = 확정 위치 수 − 건너뜀, 팔 A 유효는 `b_pair_stats.py proc_row` 규칙. 첫 무효 프로세스에서 중단(제외 규칙 없음).
- **MDE·검정력 [추론]**: E3S의 팔 상대 sd(ITL_A 4.4 %, RW_B 4.2 %, 상관 −0.09)와 E3 비 `rw_b/itl_a`의 sd 0.0611에서, 라이브 TPOT_B의 상대 sd를 4.5 %로 두면 $s_{\ln} \approx 0.063$. n=12의 MDE = (t_{0.975,11}+t_{0.80,11})·s_{ln}/√12 = 0.888·0.063 ≈ 0.056(≈ S의 5.7 %, S=1.62에서 ±0.09; KN-044:28의 상수). 예측 여유 ln(1.62/1.15) = 0.343이 MDE의 약 6배다. 단측 하한이 점추정보다 3.2 % 낮으므로 $L \ge 1.15$는 $\hat S \ge 1.188$을 뜻한다.
- **예측 [추론, 판정 아님]** (`out/predict_slice2.json`에 고정, 사전 계산: 아래 표):
| 항 | 값(ms) | 근거 |
|---|---|---|
| verify 라운드 $RW_B$ | 16.054 | E3S `cells.A0@1.numbers.mean_rw_b_ms` |
| 초안 | 1.5 ~ 2.5 | v3:137,CF §6(launch 6 × ~0.06 = 0.36 + F 0.13 + 임베딩 H2D + 로짓 D2H 0.5 MB + pick ≈ 0.5 + 동기) |
| 구멍 채움(수락 라운드만, 확률 a) | 0.18 (2 launch + F) | v3:79의 4 launch 0.31을 그룹 2 launch로 갱신 [추론] |
| R_last D2H | 0.31 | v3:132 |
| 상태 | 0.05 | v3:132 |
| 라운드 시간 | 18.0 ~ 19.2, 중심 18.7 | P1 §3의 $U_A$ 2.17~3.17에 맞춘 범위 |
| TPOT_B (a = 0.829) | 10.2 | 18.7 / 1.829 |
| S (TPOT_A 16.6 기준) | 1.62 (범위 1.53 ~ 1.71: a 0.77~0.85, 라운드 18.0~19.2) | (1+a)·16.6/라운드 |
| 손익분기 수락률($S$ = 1.15) | a ≈ 0.33 (라운드 19.2) | 1.15·19.2/16.6 − 1 |
  - 따라서 속도 위험은 수락률이 아니라 초안·채움 경로의 구현 비용 초과(예산 $T^* - RW_B$ = 26.3248 − 16.054 = 10.27 ms 대비 예측 2.7 ms)와 정확성이다. 조각 1b가 E3에서 이미 판정한 verify와 달리 이 값은 **실행 전 예측이고 라이브는 처음**이다.
  - 셀 A0의 수락률은 사람이 쓴 1K 입력의 생성이라 CPU 0.77(사람 문서)~0.83(대화) 사이가 아닐 수 있다(장르별 CPU 값: TASK-170 노트:83,103 및 `notes/00 지도.md:156`의 코드·수학 0.93, 창작 0.68). 그래서 S는 셀 실측 $a$에서 판정하고 0.829 외삽은 병기한다.

## 3. 컴파일·RSS·캐시·job 목록·일정
**RSS 예산**(24G 상한, 올리지 않는다 DEC-090:39, KN-022): 단위 job은 실측 상한 4.5 GB(M_ATT_B g2 job `peak_rss_kb`)를 넘지 않을 것으로 본다. 새 컴파일 대상 U17 T128·decode는 원소별 연산 + 2행렬곱이라 작다 [추론: 미실측]. 엔진 단위 job의 기저는 조각 1b short4 hwm 11.9 GiB(`short4_runs/u5v/short4.json` `rss_hwm_gib` 11.902)이고 MTP 층 1개 가중치 적재 증가분은 [미확인]. rss_cap kill 시 상한을 올리지 않고 로그 타임스탬프로 시간을 쓴 단계를 특정한 뒤 비병합 후퇴 또는 설계 재검토(같은 방법 세 번 금지).
**캐시**: 단위 G2 = 빈 격리 `/root/ksh/cache/t172/fc/iso/s2_<name>`(씨앗 없음, cold 먼저). 엔진 단계 = `/root/ksh/cache/t172/fc/s2/<tag>`를 `t172/fc/e3`(1.8 GB, V2 verify·프리필 형상)에서 복사해 씨앗으로 하고, 어텐션 `decode` 군은 필요 시 `t170/fc_b`에서 복사(두 원본은 건드리지 않는다). 타이밍 팔 B 캐시 `t172/fc/s2`는 `fill_b`로 채운다. 캐시 정리는 `ccache.py list/prune`(rc 0 run만).
**job 목록**(모두 `/root/ksh/tools/job run … --task TASK-172`, NPU job은 `--npu npu4,npu5 --rss-cap 24G`, CPU job은 `--npu none --rss-cap 24G`, 타이밍은 `--exclusive`; 시간은 조각 1 실측 벽시간 기준 [추론: 코드는 아직 없다]):
| # | job | 선행 | 예상 벽 | timeout | 기준 실측 |
|---|---|---|---|---|---|
| 1 | `t172_s2_g1_inputs` (CPU) | stage1 고정 | 1 min | 15 m | `t172_g1_inputs` 0.1 min |
| 2 | `t172_s2_g1_smoke` (CPU) | 1 | 1 min | 30 m | `t172_g1_smoke` 0.6 min |
| 3 | `t172_s2_g1_full` ∥ `t172_s2_g1_faults` (CPU, 스레드 합 ≤ 24) | 2 | 35 min(병렬) | 3 h / 2 h | `t172_g1_full` 63.9 min(층 3개), `t172_g1_faults` 32.1 min. MTP 한 층이라 절반 [추론] |
| 4 | `t172_s2_g1_judge` | 3 | 1 min | 10 m | `t172_g1_judge_dev1` 0.0 min |
| 5 | `t172_s2_g2_U17_decode`, `…_U17_T128`, `…_U15_mtp` | 4 + stage2 | 각 1~2 min | 15 m | `out/g2_status.tsv`(U15 15 s, U16 21 s) + job 기동 |
| 6 | `t172_s2_g2_mtp_fill` | 5 | 15 min | 60 m | `t172_g2_v2pair_L3d_u5v` 7.1, `L3s` 12.1 min |
| 7 | `t172_s2_g2_mtp_draft` | 6 | 25 min | 60 m | `L3x` 12.3, `L0` 25 min(여기선 병합·비병합 비교 2배) |
| 8 | `t172_s2_p4_mtp_logits` | 7 + stage3 | 30 min | 90 m | 5,560행 × (decode 1행 ~3~6 ms [추론]) 2팔 + cold 컴파일 |
| 9 | `t172_s2_shadow` (forced + free, cold+hot) | 8 + stage4 | 25 min | 90 m | `t172_g3_verify_u5v` 33.7 min |
| 10 | `t172_s2_g3_live` (cold+hot) | 9 | 45 min | 150 m | 위 + MTP 추가 |
| 11 | `t172_s2_short4` (+`--seed-cache`) | 10 | 20 min(씨앗 없이 cold면 ≥ 37) | 90 m | `t172_short4_u5v` 37.3 min(prefill 컴파일 800 s·1170 s, `short4.json` `prefill_s`) |
| 12 | `t172_s2_e2e` (cold+hot) | 11 | 30 min | 120 m | 14×256 라이브 ≈ 14 × 3.1 s + 로드·희소 |
| 13 | `t172_s2_fill_a`(chat-14 셀 입력 채움) + `t172_s2_offref` + `t172_s2_fill_b` | 12 + stage5 | 10 + 10 + 10 min | 40 m 각 | `t172_e3u5v_fill_b` 3.6 min |
| 14 | `t172_s2_pilot` (1 블록) | 13 | 8 min | 40 m | `t172_e3u5v_pilot` 6.8 min |
| 15 | `t172_s2_pair` (12 블록 `--exclusive`) | 14 | 115 min(chat-14 포함, 블록 약 9.6 min [추론]) | 파일럿 블록 벽 × 12 × 1.25(≈ 150 m) | E3 12블록 80.4 min(A 94.8·B 73.4 s + B0 쌍 128.5·105.5 s, `blocks.jsonl` `wall_s_script`), 팔 B가 약 +8 s 길 [추론] |
| 16 | `t172_s2_pair_r` (재현, 조건부) | 15 결과 GO·STRADDLE | 115 min | 150 m | 위 |
- 일정 [추론, 서버 벽시간만, 코드 작성·수리·검토 시간은 제외]: G1 ≈ 0.7 h → G2 ≈ 0.9 h → P4 0.5 h → 그림자 0.4 h → 라이브 G3 0.75 h → short4 0.35 h → E2E 0.5 h → 타이밍 준비 0.5 h → 12블록 1.9 h(chat-14 포함) + fill_a 0.2 h = **첫 타이밍 판정까지 약 6.5 h**(컴파일 실패·재제출 25 % 여유를 더하면 약 8.1 h), 재현 run까지 **약 8.4 h(여유 포함 10.5 h)**. 게이트 규칙상 직렬이라 한 밤에 첫 판정까지는 들어가고 재현은 다음 구간이다. chat-14 셀은 블록당 약 +2.9 min(팔 A 약 90 s + 팔 B 약 80 s [추론]), run당 +35 min이고 위 일정에 이미 넣었다. 셀을 빼면 각 12블록이 85 min이 된다.
- 사이 보고 지점: G1 결과, P4 결과, 그림자 수락률(R-M5 가드), G3 결과, 타이밍 판정.

## 4. 판정 한눈에
| 단계 | PASS 파일 | 못 넘으면 |
|---|---|---|
| S2-G1 | `out/g1_mtp.json` | 구멍 채움·순서 규약 재검토, 다음 단계 보류 |
| S2-G2 | `out/g2_U17_decode.json`, `g2_U17_T128.json`, `g2_U15_decode_mtp.json`, `g2_mtp_fill.json`, `g2_mtp_draft.json` | T128 브리지 대안(행 단위 U17, TTFT +)·비병합 후퇴 |
| S2-P4 | `out/p4_mtp_logits.json` | MTP 층 정합 실패: 믹서·정렬·rope_off 조사 |
| S2-SH | `out/s2_shadow.json` | 수락률 < 0.779면 중단·조사(v3:234) |
| S2-G3 | `out/g3_mtp_live.json` | R-M1 불합격이면 "MTP 켬 = greedy 동일" 주장 불가, 채택 보류(v3:236) |
| S2-E | `short4_runs/mtp/short4.json`, `e2e_mtp/summary.json` | 컴파일 실패·RSS 초과 시 형상 이분 |
| S2-T | `out/s2_pair/stats.json` | MISS면 중단 보고, 레버(MTP T=2 verify-후-초안, 장치 argmax)는 별도 사전 등록 |

## 5. 고정 규칙 (지휘 결정 반영: 열린 결정 5개의 권고를 전부 채택)
- **R1 초안·채움 경로**: 병합 그룹(`Engine._merged_decode(40,…)` 직접 호출)을 먼저 쓴다. `g2_mtp_draft`에서 같은 프로세스 안 비병합 `layer_forward(40)`과 바이트 비교한다. 불일치(TOLM 문턱 밖)·컴파일 실패·rss_cap이면 비병합으로 후퇴하고(+약 0.4 ms [추론], 예산 10.27 ms 대비 무시 가능, CF §3) 그 사실을 기록한다. 프로그램 구성이 바이트를 바꾼 선례(E:1159-1160, FAIL-101)가 있어 비교는 생략하지 않는다.
- **R2 타이밍 모집단**: 1차 판정 셀은 A0@1이다(DEC-089:68 "사전 지정한 1차 셀"). B0@1과 chat-14(대화 글 14개, 256토큰)는 기록 셀이다. 세 셀의 $\hat S$와 셀 실측 수락률을 같이 보고한다.
- **R3 판정·재현**: 단측 95 % 하한 $L \ge 1.15$이면 GO, GO·걸침이면 독립 재현 1회(재현값이 대표), MISS면 재현 없이 중단·보고(S2-T). 예측 여유가 MDE의 약 6배다 [추론].
- **R4 TTFT 가드**: +15 %(≈ 49 ms), 위반해도 TPOT 판정을 막지 않고 결과 첫 줄에 보고만 한다. `U17_t_shard`는 다음 조각이다. 예측 +10~25 ms [추론: 16 MB 왕복 전송 속도 미측정].
- **R5 수락률 중단 기준**: forced 풀링 생성 구간(3,378행)의 NPU 수락률 < 0.779(= 0.829 − 0.05)이면 중단하고 조사한다(v3:234 목록 순서). 시퀀스별 값(DEC-144 노이즈 0.0315 병기)은 기록만 한다. 그림자가 이 기준을 넘기 전에는 라이브 코드를 NPU에 올리지 않는다(게이트 순서).
