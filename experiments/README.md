# 초기 실험 기록

최종 실험(`karma_final.py`, `results_final/`) 이전 단계의 기록입니다. 노트북의 실행 출력은 지웠습니다.

| 폴더 | 내용 |
|---|---|
| [stage1_anchor](stage1_anchor/) | 속도 자기상관 측정, OU 앵커 결정, 학습 없는 앵커 평가, 2단계 설계안 |
| [round1_search](round1_search/) | 학습률·λ·α 탐색과 1차 학습. 앵커 위치 정보 `d`를 넣기 전의 모델이며 시드는 하나입니다. |

1차 학습의 평균 중심 오차는 KARMA 27.48 px, 앵커 없음 23.46 px로 KARMA가 더 나빴습니다. 이후 `d`를 추가한 최종 모델은 22.92 px(시드 3개 평균)입니다. 최종 결과는 [results_final](../results_final/)을 보세요.

SportsMOT 데이터와 1차 학습 가중치는 포함하지 않았습니다. 데이터 준비 방법은 [README](../README.md)에 있습니다.
