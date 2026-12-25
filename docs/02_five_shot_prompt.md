# ② Five-shot prompt (verbatim)

The five-shot main evaluation uses the same system prompt and user prompt
template as the zero-shot evaluation (`docs/01_zero_shot_prompt.md`). The only
difference is that the `{demonstrations}` slot of the `[예시]` section is
filled with the 120 locked demonstrations (24 categories x 5 examples) instead
of the empty string. See `few_shot_exam/run_*_few_shot_main_evaluation_*.py`,
which imports the zero-shot module and overrides `build_prompt`.

## Demonstration block construction

- Source file: `data/locked_5shot_demonstrations.xlsx` (sheet
  `locked_5shot_demos`; locked on 2026-09-14 by
  `development_sampling_shot_experiments/1-7_shot_exam/lock_final_5shot_demonstrations.py`).
- Rows are sorted by `(category, demo_rank)` with a stable sort.
- Each row is rendered as one line: `- {menu_name} -> {gold_label}`, with both
  fields Unicode NFC-normalized and stripped.
- The resulting 120-line block below is inserted into `{demonstrations}`
  verbatim, in this exact order, for every evaluation item and for all three
  models.

## Rendered demonstration block (all 120 lines, exact order)

```text
- (180g)한돈 명품목살 -> 구이류
- 직火 막창1인분 (소금/양념/데리)(데리야끼막창 (반찬x)) -> 구이류
- 떡갈비 -> 구이류
- 어!!쭈불이 매콤한맛 -> 구이류
- 오삼불고기백반(3인) -> 구이류
- 사골 순대국(보통) -> 국류
- 왕갈비전복해장국 -> 국류
- 우거지 양선지 해장국 -> 국류
- 미니국물(잔치육수) -> 국류
- 미니장국 -> 국류
- 홈메이드 슬로 -> 기타
- [5가지맛] 치파포 V5™ -> 기타
- 청양순살고추마요 -> 기타
- 모듬오뎅 -> 기타
- 크림치즈새우퐁듀 -> 기타
- 교자만두 -> 만두류
- 마라 왕교자 4p -> 만두류
- 만두 1인 세트 -> 만두류
- 달인 군만두 -> 만두류
- (검정) 탐나 문어만두 6개 -> 만두류
- [대표]날치알 크림 우동 파스타(기본) -> 면류
- 마제소바(+차슈추가) -> 면류
- 빼쉐크레마 -> 면류
- 대파우동 -> 면류
- 비빌수록 군침도는 오색  [비빔국수] -> 면류
- 미나리무침 -> 무침류
- 별미 갑오징어 무침회(갑오징어무침회) -> 무침류
- 오징어숙회무침 -> 무침류
- 통골뱅이무침 -> 무침류
- 무말랭이무침(120g) -> 무침류
- 상큼한백김치(1팩) -> 반찬류
- 묵은지 -> 반찬류
- 군침이 싸악~ 도네, 오징어 젓갈 -> 반찬류
- 통영어리굴젓(150g) -> 반찬류
- (쫄깃탱글~)낙지젓무침(100g) -> 반찬류
- 제육덮밥 -> 밥류
- 치킨마요덮밥 도시락 -> 밥류
- 불고기야채비빔밥 -> 밥류
- 날치알주먹밥 -> 밥류
- 볶음김치참치마요 -> 밥류
- 갈치구이 정식(3조각) -> 복합메뉴
- 치즈돈까스도시락[[NO컷팅]] -> 복합메뉴
- 치킨 포테이토 -> 복합메뉴
- 곱창+막창 반반(알찬세트 2인) -> 복합메뉴
- 알싸한마늘보쌈(대(3~4人+쟁반국수) -> 복합메뉴
- [ 2~3인 ] 치킨 로제떡볶이(2~3인분) -> 볶음류
- 1인치즈폭포떡볶이 -> 볶음류
- 국물떡볶이 -> 볶음류
- [점심특선]열탄제육볶음 -> 볶음류
- 로제떡볶이 -> 볶음류
- 해물부추전 -> 부침류
- 메밀전병(2개 썰어서) -> 부침류
- 메밀전병 -> 부침류
- [BEST]모듬전 -> 부침류
- 육전(추가메뉴) -> 부침류
- 황제물회[해산물 듬뿍](황제물회(중) 3인) -> 비가열류(생식)
- 바질 카프레제(R) -> 비가열류(생식)
- 우연이 -> 비가열류(생식)
- 생연어회 20p -> 비가열류(생식)
- 완도산 광어+도다리(대4인(야채사발면음료수매운탕포함) -> 비가열류(생식)
- 소스 추가) 갈릭디핑 소스 -> 사이드메뉴
- 추억의 쫄면 사리 -> 사이드메뉴
- 겉절이 -> 사이드메뉴
- 가오리젓갈(130g) -> 사이드메뉴
- 중국당면(4줄) -> 사이드메뉴
- 막대 아이스크림(바밤바) -> 소수류
- 펠리치따 2콤보 젤라또(블루베리+씨쏠트카라멜각120g -> 소수류
- 그래놀라그릭요거트(그릭요거트100g+수제그래놀라50g) -> 소수류
- 단호박비건스프(200g) -> 소수류
- 100%모짜렐라치즈 -> 소수류
- 풀드포크 L -> 외국식
- 미트볼페퍼로니피자 M -> 외국식
- 베이컨체다치즈 피자(L) -> 외국식
- 콘치즈 피자(L) -> 외국식
- 리얼고구마(R (25cm)) -> 외국식
- 산 막사볼 -> 음료·차류
- 식후 혈당 관리 여주차(500ml) -> 음료·차류
- 흑당죠리퐁밀크 ONLY ICE(24oz) -> 음료·차류
- 카라멜 마끼아또 -> 음료·차류
- 옥수수수염차 -> 음료·차류
- 크림 치즈 크래커 -> 제과류
- 나초와 살사(Nachos & Tomato Salsa) -> 제과류
- 바나나 크레페 -> 제과류
- 더블초코칩 크루키 -> 제과류
- 옛날팥빙수 -> 제과류
- 프레쉬버거 -> 제빵류
- (14가지맛)마틸다아메리칸뚱와플(단품) -> 제빵류
- 통다리살 치킨 랩 -> 제빵류
- 싱글 치즈버거 -> 제빵류
- 비프 라구 토스트 -> 제빵류
- 고등어조림정식(고등어실속(조림만 2인분)) -> 조림류
- 일반미니족(中) -> 조림류
- 어리굴젓보쌈(소) -> 조림류
- 직화족발 (실속 고기만)(소 (600g)) -> 조림류
- 불보쌈(4인상(4~5인)) -> 조림류
- 뱅쇼ㅡ유러피안갬성(괴물용량1L캔 (ICE)) -> 주류
- 한라토닉 -> 주류
- 맑은동동주 -> 주류
- 유노비진17(아이짱) / 900ml -> 주류
- 페이레스 솔란, 까베르네 소비뇽 -> 주류
- jukstaurant(짬뽕달인레시피)삼선짬뽕죽 -> 죽류
- 항암현미채소죽 -> 죽류
- 죽순버섯 -> 죽류
- 김치콩나물죽 (반죽) -> 죽류
- jukstaurant(재료토종/맛MZ)녹두죽 -> 죽류
- 알곤이찜[재주문 1위메뉴](소) -> 찜류
- 모둠순대 -> 찜류
- 해물의 꽃 게찜(대) -> 찜류
- [1인]꽃게찜(절단꽃게)(1인) -> 찜류
- 수입 삼겹 국산김치찜(1인세트) -> 찜류
- 해물아구지리(특대(5인기준)) -> 탕·찌개·전골류
- 갈비탕[곱] -> 탕·찌개·전골류
- 대동 부대찌개 -> 탕·찌개·전골류
- [얼큰하고 녹진한] 소곱창전골(대) -> 탕·찌개·전골류
- 30년전통육개장(NEW?) -> 탕·찌개·전골류
- 콘크런치 오징어 -> 튀김류
- 탕수육(소) -> 튀김류
- 리치킨BBQ(L) -> 튀김류
- [왜..자..꾸..생각나지..]매운 마늘간장치킨 -> 튀김류
- 바베큐 통날개 치킨 -> 튀김류
```

A fully rendered example prompt for one target menu item is therefore the
template in `docs/01_zero_shot_prompt.md` with the block above in `[예시]` and
the target menu name in `[메뉴명]`.
