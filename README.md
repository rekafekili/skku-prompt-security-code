# skku-prompt-security-code

**한국어 프롬프트 가역 가명화 평가 연구 (A안)**의 실험 코드, 합성 벤치마크 데이터셋, 논문 LaTeX 소스 전용 폴더입니다.

## 연결된 폴더 및 백업 링크

| 구분 | 경로 / 링크 | 비고 |
|---|---|---|
| **연구 코드 폴더 (현재 폴더)** | [skku-prompt-security-code](file:///Users/choseongyun/Documents/GitHub/skku-prompt-security-code) | 로컬 Git 코드 폴더 (`Documents/GitHub/skku-prompt-security-code`) |
| **연구 코드 원격지 (GitHub 예정)** | `https://github.com/rekafekili/skku-prompt-security-code` | 현재 로컬 Git 운영 (코드 확장 시 Private 원격 연결 예정) |
| **연구 자료 폴더 (로컬)** | [skku-prompt-security-research](file:///Users/choseongyun/Documents/SKKU/skku-prompt-security-research) | 선행연구·기획서·회의록 폴더 (`Documents/SKKU/skku-prompt-security-research`) |
| **연구 자료 백업 (Google Drive)** | [Google Drive 열기](https://drive.google.com/drive/computers) | Google Drive 앱 `컴퓨터 > 내 Mac > skku-prompt-security-research` 동기화 등록 후 폴더 공유 링크로 교체 |

---

## 데이터 보안 원칙

- 본 코드 저장소에는 **100% 합성(Synthetic) 프롬프트 벤치마크**와 재현 코드만 포함하며, 실제 사용자 프롬프트 원자료나 개인정보 파일은 절대 커밋하지 않습니다.
- 선행연구 PDF, 회의록·녹화본, 투고 전략 문서는 연구 자료 폴더(`skku-prompt-security-research`)에서 관리하며, 코드에서 참조가 필요할 경우 `.env`의 `RESEARCH_DIR` 환경변수를 사용합니다.

## 폴더 구조

- `experiments/pilot_josa/`: 한국어 가명화 조사 오류 파일럿 실험 (`josa.py`, `run_pilot.py`, 결과 요약)
- `src/`: 한국어 조사 결정론적 교정, 가명 생성 및 Alias Vault, 외부 LLM 평가 파이프라인
- `benchmarks/`: 100% 합성 한국어 프롬프트 벤치마크 데이터셋
- `paper/`: 논문 및 포스터 LaTeX 소스
