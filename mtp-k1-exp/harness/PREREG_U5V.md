<!-- TASK-172: 안 B 조각 1b 사전 등록 — GDN 2스텝 커널 U5v. 지휘 작성 2026-12-23. 근거: DEC-145, Antigravity ARCH_RES_U5V.md(브랜치 arch-review d0abef41, 착수 조건부), architect U5V_DESIGN_DRAFT.md(형태 2). 정확성 실행보다 먼저 sha 고정(out/PREREG_U5V.sha256, FAIL-068). -->
# PREREG_U5V — 안 B 조각 1b: U5v 커널과 V2 GDN 경로 (TASK-172)

- 상위 규칙: `PREREG_slice1.md`(sha 8f8910fb…)의 G1 규칙(§1), G2 통과 조건(§2), E3(§3.2, $U_B$ = 2.70 ms), `PREREG_slice1_DEV1.md`, `PREREG_E3_ADDENDUM.md`. 이 파일은 U5v 부분만 더한다. 결정은 [[DEC-145]]다.
- **커널 형태(고정)**: ARCH_RES_U5V 질문 1~3의 권고 형태다.
  - 서명은 `gdn_decode_v2_hv_shard(mixed_qkv bf16[Two,Dconv], conv_weight, g f32[Two,Hv], beta f32[Two,Hv], ssm_cache MutTensor shard(Hv.o), conv_cache MutTensor broadcast, gather_index i32[One], scatter_index i32[Two]) -> core bf16[Two,Hv.org,Dhv].broadcast()`.
  - 두 스텝은 SSA로 언롤하고, 스텝 2는 스텝 1의 새 상태를 DRAM 왕복 없이 읽는다.
  - conv는 5프레임 창 한 개(`concat(conv0, mixed)`)에서 `slice` 두 번으로 만들고, 모든 단계에 `compiler_hints(layout={Chip: Broadcast})`를 붙인다.
  - 두 상태는 [Two,…]로 모아 ssm·conv 각각 scatter 1회와 `copy_` 1회를 한다.
  - core는 [Two,…] shard(Hv.o)로 모은 뒤 `all_gather` 1회로 낸다.
  - n=2일 때 `scatter_index` = [현재, 짝], n=1일 때 [현재, 0]이다. 호스트는 `scatter_index[0] ≠ scatter_index[1]`을 단언한다.
  - 컴파일 config는 `build_u5`와 같다(`hierarchical_tactic_population=False`, `kernels/sdk_units.py:691-697`). 다른 커널과 한 프로그램으로 묶지 않는다.
- **비상 후퇴(고정)**: U5v 2칩 컴파일이 서로 다른 수정 2회 뒤에도 실패하거나 rss_cap(24G)에 걸리면, 봉인 U5 2회 + 별도 TCL 결합 커널 `concat_core_b2`로 간다(ARCH_RES_U5V 질문 4). 상한은 올리지 않는다([[DEC-090]]:39).

## 1. G1 (CPU 시뮬레이터) — `out/g1_u5v.json`
| 검사 | 사례 | 기준 | 통과 |
|---|---|---|---|
| u1 단위 바이트 | 층 0·1(GDN), S0 p0 96..99(r0 0..3)와 L0 p0 4096..4099, n=2 수락 역할·거절 역할·n=1 | **봉인 U5 "decode"를 같은 입력으로 두 번 순차 호출**(호출 1은 현재 슬롯 gather·scatter, 호출 2는 현재 슬롯 gather·짝 슬롯 scatter. 이것이 독립 오라클이다, KN-002) | core 두 행, ssm·conv의 현재·짝 슬롯 바이트 동일. 나머지 슬롯(슬롯 0 제외) sha 불변 |
| u2 n=1 | 행 1에 행 0과 다른 유한 입력(극단 스케일 포함) | 같은 입력의 n=2 실행 행 0, 봉인 U5 1회 | core 행 0이 n=2 행 0과 바이트 동일, 현재 슬롯 = U5 1회, 짝 슬롯 불변, 슬롯 0만 갱신 |
| u3 HF 대조 | u1의 n=2 수락 사례 | golden_v1 층 텐서 행 p0·p0+1(H) | TOL `p4_layer` 층 유형 행(rel_l2·rel_max_loose) |
| u4 엔진 경로 | `V2Engine` merged=True, GDN을 U5v로 바꾼 경로, 층 0·1·3, PREREG_slice1 §1 b~h 사례 | 같은 판정기(`g1_judge_dev1.py` 규칙) | §1 판정 규칙 그대로 |
| 결함 주입 | (가) 스텝 2가 스텝 1 이전 상태를 읽음, (나) scatter 두 슬롯 뒤바꿈, (다) n=1에서 짝 슬롯에 씀, (라) conv 창 한 칸 밀림 | 위 검사 | 결함마다 판정 검사 하나 이상이 잡아야 한다(못 잡으면 규칙 재정의) |

## 2. G2 (NPU, 2칩, cold+hot, 단위당 job, `--rss-cap 24G`) — ARCH_RES_U5V 질문 5 매트릭스
1. **G2-1 격리 `U5v:V2`**(단독 job, 빈 격리 캐시, 제한 20분): u1 사례를 NPU에서 돌린다. core 행별·ssm·conv의 현재·짝 슬롯을 **같은 job 안 봉인 U5 "decode" 2회 호출 결과**와 대조한다. 정확도는 행 단위로 판정한다: ssm은 TOL GDN 행, conv는 바이트 동일. 비대상 슬롯 sha 불변, cold = hot 바이트 동일, 컴파일 실패 0, 비유한 값 0.
2. **G2-2 n=1**(`--ensure`): u2 사례. 행 0 바이트가 n=2 행 0과 같아야 하고, 짝 슬롯 불변, 슬롯 0만 갱신, 새 캐시 파일 0.
3. **G2-3 역할 4조합**(`--ensure`): (현재,[현재,짝]), (짝,[짝,현재]), (현재,[현재,0]), (짝,[짝,0])에서 새 컴파일 0. 신규 커널은 `FURIOSA_TORCH_LOG=trace` 별도 프로세스로 CPU fallback 0을 세고, 양성 대조 1건을 둔다.
4. **G2-4 엔진 직결 층 쌍 merged=True**([[FAIL-101]] 재발 방지): `g2_v2pair_{L0,L1,L3d,L3s,L3x}`를 merged=True, 변형 r로 다시 돈다. `R1 'V2'`의 장치 출력을 그대로 U5v에 넣고, U5v core를 그대로 `M_GDN_B2c_r`에 넣는다. 카운터 `core_join_calls` = 0, `r1s_view_rows` = 0, 변형 r의 `conforms` = 0을 실제로 센다. 판정은 PREREG_slice1 §2 통과 조건과 DEV1 판정기 그대로다. 변형 s는 기록만 한다.
- 순서: G1 PASS → G2-1 → G2-2 → G2-3 → G2-4. 앞 단계가 PASS하기 전에는 다음 단계를 내지 않는다.

## 3. G3·시간
- G3: `run_g3_verify.sh`를 merged=True·U5v 경로로 돈다. 규칙은 PREREG_slice1 G3(R-M1·R-M3·범위·hot)와 같다.
- E1 재선별: §3.1 공식 그대로 두 job을 돈다. 안 B 기준 미측정 최선값은 $U_{B}$를 쓴다. 명백 미달 식은 $D_{iso}(r) - 1.678\,SE + U_{B,min} > 9.7729$이고, $U_{B,min}$ = 1.04 ms다(v3 §4 $\Delta_B$ 하한). 명백 미달이면 중단·보고하고, 아니면 E3로 간다.
- E3: `PREREG_E3_ADDENDUM.md` 그대로 하되, 팔 B 엔진만 U5v 경로다. 통과식의 3.17은 2.70으로 바꾼다(PREREG_slice1 §3.2 "안 B는 3.17 대신 2.70"). 시작 전에 E3 고정 목록을 U5v 파일까지 포함해 다시 고정한다(새 sha 파일).
- 예측 [추론, 판정 아님]: U5v 경로 D_iso(r) 0.0~1.2 ms(ARCH_RES_U5V 질문 4 표), E3 $\bar D$ 대리값 r2 기반 약 3.3 ms.
