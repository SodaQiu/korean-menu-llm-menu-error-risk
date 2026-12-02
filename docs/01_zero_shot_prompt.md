# ① Zero-shot prompt (verbatim)

This is the exact Korean prompt used in the zero-shot main evaluation. The same
system prompt and user template are embedded, character for character, in all
three evaluation scripts (`zero_shot_exam/run_gpt_zero_shot_main_evaluation_gpt.py`,
`run_claude_zero_shot_main_evaluation_claude.py`,
`run_gemini_zero_shot_main_evaluation_gemini.py`); identity across the three
files has been verified programmatically.

Menu names are Unicode NFC-normalized and stripped of surrounding whitespace
before insertion (`normalize_text`).

## System prompt

```text
당신은 한국 배달앱 메뉴명을 회사 메뉴 분류체계로 분류하는 분류기입니다.
반드시 아래 24개 분류명 중 하나만 출력합니다.
```

## User prompt template

In zero-shot runs the `{demonstrations}` slot is filled with the empty string,
so the `[예시]` section is empty. `{menu_name}` is replaced with the
NFC-normalized target menu name.

```text
다음 메뉴명을 아래 분류 목록 중 정확히 하나로 분류하세요.

[분류 목록과 하위 유형]
- 구이류: 소, 돼지, 닭, 양, 오리, 해물, 부속
- 국류: 국
- 기타: 음식이 아닌 항목(배달 안내·옵션·추가 요금·상차림비 등)
- 만두류: 찐만두, 군만두, 물만두
- 면류: 라면, 라멘, 우동, 국수, 수제비, 중화면, 파스타
- 무침류: 해물, 회, 기타무침류
- 반찬류: 김치류, 나물류, 무침류, 장아찌, 장류, 젓갈류, 조림류
- 밥류: 국밥, 볶음밥, 비빔밥류, 덮밥류, 간편밥류
- 복합메뉴: 정식·코스, 세트·콤비네이션, 도시락류
- 볶음류: 육류볶음, 해산물볶음, 떡볶이
- 부침류: 전류, 적류
- 비가열류(생식): 회·사시미류, 샐러드류, 과일류
- 사이드메뉴: 소스류, 추가메뉴, 추가재료
- 소수류: 스프, 유제품, 빙과(아이스크림·빙수)
- 외국식: 케밥류, 동남아식, 피자류, 타코류
- 음료·차류: 차류, 커피, 과일∙채소류음료, 탄산음료, 우유음료, 두유음료, 발효음료, 기능성음료, 물
- 제과류: 쿠키·비스킷류, 슈과자류, 케이크류, 파이·타르트류, 전통과자류
- 제빵류: 샌드위치, 버거, 핫도그
- 조림류: 육류조림, 해산물조림
- 주류: 발효주류, 증류주류, 주정
- 죽류: 일반죽류, 이유식류
- 찜류: 육류찜, 해산물찜
- 탕·찌개·전골류: 탕, 찌개, 전골
- 튀김류: 육류튀김, 해산물튀김, 야채튀김

[분류 원칙]
- 분류체계의 하위 유형에 명시된 음식은 해당 대분류로 분류한다.
- 명시되지 않은 음식은 조리 형태(구이·튀김·찜·조림·볶음·부침 등)를 기준으로 분류한다.
- 서로 다른 음식을 묶어 파는 메뉴는 복합메뉴로, 같은 음식의 맛·부위·수량 변형은 그 음식 기준으로 분류한다.
- 위 기준으로 분류할 수 없는 외국 요리는 외국식으로 분류한다.
- 음식이 아닌 항목(배달 안내·옵션·추가 요금·상차림비 등)은 기타로 분류한다.

[예시]
{demonstrations}

[메뉴명] "{menu_name}"

[출력 형식]
24개 분류명 중 하나만 그대로 출력하세요.
도구 출력에는 main_category와 confidence만 포함하세요. main_category는 24개 공식 카테고리 중 하나이고, confidence는 0에서 1 사이 숫자입니다.
```

## Output constraint

All three models are called with a forced tool (function) invocation named
`classify_menu`, whose schema restricts `main_category` to the 24 official
category labels (enum) and requires `confidence` as a number in [0, 1]. See
`docs/04_api_settings.md` for per-model details.
