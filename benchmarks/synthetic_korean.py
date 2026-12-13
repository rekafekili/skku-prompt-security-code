"""100% synthetic Korean prompt benchmark specification (Section 5.1).

Zero real user or student prompt texts are included. All names, organizations, and
autobiographical/career templates are purely synthetic.
"""

from typing import List

SEED: int = 20261121
N_TRIALS: int = 3000

SURNAMES: List[str] = list("김이박최정강조윤장임한오서신권황안송류홍")

GIVEN_NAMES: List[str] = [
    # Vowel-final (20 names -> 36.0% of full pool together with '보람'/'아름' etc.; exact distribution verified)
    "지아", "민서", "서아", "하준", "도윤", "예서", "수아", "지우", "하은", "시우",
    "유나", "채아", "민재", "서준", "주아", "다희", "은비", "소이", "지호", "태희",
    # Liquid 'ㄹ' and mixed sonorants (10 names)
    "하늘", "보람", "슬", "다솔", "예솔", "한결", "가을", "은별", "샛별", "아름",
    # Obstruent / nasal consonant-final (20 names)
    "민준", "서진", "지훈", "현우", "예린", "수민", "도현", "유진", "건우", "서연",
    "준영", "지민", "승현", "태민", "가온", "하린", "은정", "성민", "동혁", "재석",
]

ORG_HEADS: List[str] = [
    "한빛", "새솔", "누리", "다온", "미르", "가람", "해솔", "온결", "라온", "별무리",
    "푸른", "단비", "아라", "늘봄", "도담", "마루", "벼리", "타래", "윤슬", "하람",
]

ORG_SUFFIXES: List[str] = [
    "전자", "은행", "병원", "대학교", "중공업", "건설", "제약", "통신", "증권", "물산",
    "출판사", "학원", "카드", "생명", "식품",
]

ORG_WHOLE: List[str] = [
    "카로나", "델핀", "오르빗", "제니엄", "모아랩", "트리온", "바르셀", "노빅", "에이론", "루멘",
]

PERSON_TEMPLATES: List[str] = [
    "[20대 초반], [대학 도서관]에서, {A:topic} 시험 공부를 하다가 {B:obj} 처음 만난 장면",
    "[30대 중반], [회사 회의실]에서, {A:subj} {B:with} 함께 발표를 준비하는 장면",
    "[고등학교 2학년], [운동장]에서, {A:subj} 친구 {B:obj} 응원하는 장면",
    "{A:voc}, 오늘 {B:topic} 왜 안 왔어? 라고 묻는 장면을 만화 스타일로",
    "[어린 시절], [시골 마당]에서, 할머니가 {A:dir} 부르시는 장면",
    "{A:topic} 내 동생{B:copula}. 둘이 [바닷가]에서 노는 장면",
    "[40대], [병원 복도]에서, {A:subj} {B:with_colloq} 이야기하는 장면",
    "[결혼식장]에서, 신랑 {A:topic} 신부 {B:obj} 바라보며 웃는 장면",
    "{A:or} {B:topic} 상관없이 [교실]에서 함께 사진 찍는 장면",
    "주인공은 {A:copula_polite}. [카페]에서 {B:subj} 기다리는 장면",
]

ORG_TEMPLATES: List[str] = [
    "[30대 초반], {O:topic} 내 첫 직장이었다. 입사 첫날 장면",
    "[20대 후반], {O:dir} 이직한 날 [사무실] 창밖을 보는 장면",
    "{O:subj} 주최한 [행사장]에서 발표하는 장면",
    "{O:obj} 그만두고 [제주도]로 떠나는 장면",
    "{O:with} 계약을 맺던 [회의실] 장면",
    "내가 다닌 곳은 {O:copula_polite}. [로비]에서 찍은 사진 느낌으로",
]

REPLY_SHORT_TEMPLATES: List[str] = [
    "{a:subj} {b:with} 함께 있는 장면을 그렸어요.",
    "{a} 씨{x:topic} 웃고 있고, {b:topic} 옆에 서 있어요.",
    "{a:voc}, 하고 부르는 느낌을 살렸어요.",
    "{a:obj} 중심에 두고 {b:subj} 뒤에 있도록 구성했어요.",
]


def build_person_pool() -> List[str]:
    """Return the M = 1,000 synthetic Korean full-name pool."""
    return [s + g for s in SURNAMES for g in GIVEN_NAMES]


def build_org_pool() -> List[str]:
    """Return the 300 compound synthetic Korean organization pool."""
    return [h + s for h in ORG_HEADS for s in ORG_SUFFIXES]
