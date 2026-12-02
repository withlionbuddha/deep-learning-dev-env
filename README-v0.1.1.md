# Deep Learning Dev Environment

> Docker, WSL 2, VS Code Dev Containers 기반의 딥러닝 개발 환경 저장소입니다.  
> TensorFlow XPU, PyTorch XPU, OpenVINO, NVIDIA CUDA, Numpy XPU 환경을 목적별로 분리하여 관리합니다.

[![Docker](https://img.shields.io/badge/Docker-Dev%20Container-blue)](https://www.docker.com/)
[![Python](https://img.shields.io/badge/Python-3.10-yellow)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook%20%7C%20Lab-orange)](https://jupyter.org/)
[![WSL2](https://img.shields.io/badge/WSL-2-green)](https://learn.microsoft.com/windows/wsl/)
[![CUDA](https://img.shields.io/badge/NVIDIA-CUDA-76B900)](https://developer.nvidia.com/cuda-toolkit)
[![Intel](https://img.shields.io/badge/Intel-XPU-0071C5)](https://www.intel.com/content/www/us/en/developer/tools/oneapi/overview.html)

---
## 0. 라이선스(License)

> 본 섹션은 연구 사용권 부여 대상과 제한 대상을 명시합니다.  
> 특히 **적격 학술 사용자**, **제한 대상 교육·홍보 주체**, **단독 사용 제한**, **상충 시 본 조항 우선 적용** 부분을 반드시 확인해야 합니다.

### 0.1 License — Eligible Users for Grant of Research Rights

**10. Eligible Users for Grant of Research Rights**

The Grant of Research Rights under Section 2 is granted **only to Eligible Academic Users** as defined in this Section.

However, even if an individual or entity qualifies as an Eligible Academic User, **no Research Use rights to the Software shall be granted** if such individual or entity falls under the category of **Restricted Educational or Promotional Entities**.

**“Eligible Academic Users”** means students enrolled in, or individuals who majored in, electrical and electronic engineering, computer engineering, software engineering, artificial intelligence, data science, or other computer-related academic disciplines.

**“Restricted Educational or Promotional Entities”** means instructors, educators, training providers, educational content providers, educational institutions, or any other individuals or entities that lecture, teach, train, promote, sell, distribute, or otherwise disseminate content suggesting that artificial intelligence-based code generation tools, including so-called **“vibe coding,” make software developers, experts in computer-related academic disciplines, or professional development personnel unnecessary**.

Educational or learning use of the Software is permitted **only for individuals or entities that qualify as Eligible Academic Users and do not fall under the category of Restricted Educational or Promotional Entities**.

Individuals or entities that do not satisfy the eligibility requirements stated in this Section **may not use the Software independently**.

However, if an individual or entity that does not fall under the category of Restricted Educational or Promotional Entities needs to use the Software for academic research, such individual or entity **must include at least one Eligible Academic User as a research participant**.

The above exception **does not apply to Restricted Educational or Promotional Entities**.

Even if a Restricted Educational or Promotional Entity includes an Eligible Academic User as a research participant, **no Research Use rights to the Software shall be granted**.

In the event of any conflict between the Grant of Research Rights under Section 2 and this Section, **this Section shall prevail**.


**10. 연구 사용권 부여 대상자**

제2조에 따른 연구 사용권은 본 조항에서 정의한 **적격 학술 사용자에게만** 부여됩니다.

다만, 개인 또는 단체가 적격 학술 사용자에 해당하더라도, 해당 개인 또는 단체가 **제한 대상 교육·홍보 주체에 해당하는 경우에는 본 소프트웨어에 대한 연구 사용권이 부여되지 않습니다**.

**“적격 학술 사용자”**란 전기·전자공학, 컴퓨터공학, 소프트웨어공학, 인공지능, 데이터사이언스 또는 그 밖의 컴퓨터 관련 학문 분야에 재학 중인 학생 또는 해당 분야를 전공한 사람을 의미합니다.

**“제한 대상 교육·홍보 주체”**란 인공지능 기반 코드 생성 도구 또는 이른바 **“vibe coding”을 포함한 도구가 소프트웨어 개발자, 컴퓨터 관련 학문 분야의 전문가 또는 전문 개발 인력을 불필요하게 만든다는 취지의 내용을** 강의, 교육, 훈련, 홍보, 판매, 배포하거나 기타 방식으로 전파하는 강사, 교육자, 훈련 제공자, 교육 콘텐츠 제공자, 교육기관 또는 그 밖의 개인·단체를 의미합니다.

본 소프트웨어의 교육 목적 또는 학습 목적 사용은 **적격 학술 사용자에 해당하고, 제한 대상 교육·홍보 주체에 해당하지 않는 개인 또는 단체에게만 허용됩니다**.

본 조항에 명시된 자격 요건을 충족하지 않는 개인 또는 단체는 **본 소프트웨어를 단독으로 사용할 수 없습니다**.

다만, 제한 대상 교육·홍보 주체에 해당하지 않는 개인 또는 단체가 학술 연구를 위하여 본 소프트웨어를 사용할 필요가 있는 경우, 해당 개인 또는 단체는 반드시 **최소 1명 이상의 적격 학술 사용자를 연구 참여자로 포함하여야 합니다**.

위 예외는 **제한 대상 교육·홍보 주체에는 적용되지 않습니다**.

제한 대상 교육·홍보 주체가 적격 학술 사용자를 연구 참여자로 포함하더라도, **본 소프트웨어에 대한 연구 사용권은 부여되지 않습니다**.

제2조에 따른 연구 사용권 부여 조항과 본 조항이 상충하는 경우, **본 조항이 우선 적용됩니다**.

---

## 1. 개요

이 저장소는 딥러닝 실습과 개발 환경을 Docker Compose와 VS Code Dev Containers로 분리 관리하기 위한 개발 환경입니다.

기반 저장소는 다음과 같습니다.

```text
Base repository : git@github.com:withlionbuddha/oa-docker.git
Base branch     : experiment/debian-gpu-jupyter-env
Current repo    : git@github.com:withlionbuddha/deep-learning-dev-env.git
```

---

## 2. 주요 목적

- Windows + WSL 2 + Docker Desktop 기반 딥러닝 실습 환경 구성
- Linux + NVIDIA CUDA 기반 딥러닝 실습 환경 구성
- Jupyter Notebook / JupyterLab 실행 환경 제공
- TensorFlow XPU, PyTorch XPU, OpenVINO, NVIDIA CUDA 환경 분리
- Intel GPU/XPU, NVIDIA GPU, CPU 기반 실험 환경을 목적별로 관리
- VS Code Dev Containers에서 필요한 환경만 선택 실행
- Docker Compose profile 기반 서비스 실행 관리
- 컨테이너 내부 Jupyter 포트는 `8888`로 통일
- 외부 접속 포트는 `.env`와 compose 파일에서 환경별로 분리

---

## 3. 지원 환경

### JupyterLab 포함 프로필

| 환경 | Compose 파일 | 서비스 | 프로필 | 접속 주소 예시 |
|---|---|---|---|---|
| WSL Intel TensorFlow XPU | [`docker-compose-wsl-intel-xpu-tensorflow-jupyter.yml`](docker-compose-wsl-intel-xpu-tensorflow-jupyter.yml) | `wsl-intel-xpu-tensorflow-jupyter-dev` | `wsl-intel-xpu-tensorflow-jupyter` | `http://localhost:8889` |
| WSL Intel PyTorch XPU | [`docker-compose-wsl-intel-xpu-pytorch-jupyter.yml`](docker-compose-wsl-intel-xpu-pytorch-jupyter.yml) | `wsl-intel-xpu-pytorch-jupyter-dev` | `wsl-intel-xpu-pytorch-jupyter` | `http://localhost:8890` |
| WSL Intel Iris Xe 2.8 PyTorch XPU | [`docker-compose-wsl-intel-irisxe-2.8-xpu-pytorch-jupyter.yml`](docker-compose-wsl-intel-irisxe-2.8-xpu-pytorch-jupyter.yml) | `wsl-intel-irisxe-2.8-xpu-pytorch-jupyter-dev` | `wsl-intel-irisxe-2.8-xpu-pytorch-jupyter` | `http://localhost:8890` |
| WSL Intel OpenVINO | [`docker-compose-wsl-intel-xpu-openvino-jupyter.yml`](docker-compose-wsl-intel-xpu-openvino-jupyter.yml) | `wsl-intel-xpu-openvino-jupyter-dev` | `wsl-intel-xpu-openvino-jupyter` | `http://localhost:8891` |
| WSL NVIDIA CUDA | [`docker-compose-wsl-intel-nvidia-cuda.yml`](docker-compose-wsl-intel-nvidia-cuda.yml) | `intel-nvidia-cuda-dev` | `wsl-nvidia-cuda` | `http://localhost:8892` |
| Linux NVIDIA CUDA | [`docker-compose-linux-nvidia-cuda.yml`](docker-compose-linux-nvidia-cuda.yml) | `linux-nvidia-cuda-dev` | `linux-nvidia-cuda` | `http://localhost:8893` |

Jupyter가 없는 XPU 프로필은 터미널에서 연산을 실행하는 용도입니다. 해당 프로필에 이 표의 Jupyter 포트는 적용되지 않습니다.

---

## 4. 저장소 구조

- `.devcontainer/`: VS Code 환경별 설정. 각 `devcontainer.json`의 `dockerComposeFile`이 사용할 Compose 파일을 지정합니다.
- `docker-compose-*.yml`: 환경별 서비스, 프로필, 마운트, 포트 설정입니다.
- `Dockerfile.*`: 각 Compose 서비스의 `build.dockerfile`이 가리키는 이미지 정의입니다.
- [`.env.example`](.env.example): 호스트 경로와 포트 변수 예제입니다. `.env`로 복사해 사용합니다.
- [`README-v0.1.0.md`](README-v0.1.0.md): 이전 버전의 문서입니다.

---

## 5. 사전 요구사항

### Windows + WSL 2 환경

- Windows 10/11
- WSL 2
- Docker Desktop
- VS Code
- VS Code Dev Containers 확장
- NVIDIA GPU 사용 시 Windows용 NVIDIA Driver
- Intel XPU 사용 시 Intel GPU 관련 런타임 확인 필요

### Linux + NVIDIA CUDA 환경

- Linux
- Docker Engine
- NVIDIA Driver
- NVIDIA Container Toolkit
- NVIDIA GPU

---

## 6. 환경 변수 설정

저장소 루트에서 [`.env.example`](.env.example)을 `.env`로 복사한 뒤 호스트 경로를 실제 환경에 맞게 수정합니다. 기존 `.env`를 쓰는 경우 WSL CUDA의 호스트 포트를 지정하려면 `WSL_NVIDIA_CUDA_HOST_PORT=8892`를 추가합니다.

```env
ENV='dev'
SOURCE_PATH=/mnt/host/f/deeplearningmeorispace
DRIVE_PATH=/mnt/host/e/drive
AI_COMPUTE_BENCHMARK_PATH=/mnt/host/f/ai-compute-benchmark
COMPOSE_PROJECT_NAME=c-deeplearning
WORKSPACE_DIR=/home/workspace
PROJECT_A=deep-learning-core
PROJECT_B=ai-compute-benchmark
PROJECT_C=meori-hr-ai
PYTHONPATH=${WORKSPACE_DIR}/${PROJECT_A}:${WORKSPACE_DIR}/${PROJECT_B}:${WORKSPACE_DIR}/${PROJECT_C}
JUPYTER_HOST_PORT=8889
PYTORCH_XPU_HOST_PORT=8890
OPENVINO_HOST_PORT=8891
WSL_NVIDIA_CUDA_HOST_PORT=8892
LINUX_NVIDIA_CUDA_HOST_PORT=8893
XPU_HOST_PORT=8894
```

| 변수 | 의미 |
|---|---|
| `SOURCE_PATH` | `WORKSPACE_DIR`에 바인드 마운트할 호스트 작업 폴더 |
| `DRIVE_PATH` | `/home/drive`에 읽기 전용으로 연결할 호스트 경로 |
| `AI_COMPUTE_BENCHMARK_PATH` | 별도 벤치마크 마운트를 사용하는 프로필의 호스트 경로 |
| `COMPOSE_PROJECT_NAME` | Compose 프로젝트 이름 |
| `WORKSPACE_DIR` | 컨테이너의 작업 디렉터리이자 `SOURCE_PATH`의 마운트 대상 |
| `PROJECT_A`, `PROJECT_B`, `PROJECT_C` | 작업 폴더 아래 프로젝트 디렉터리명 |
| `PYTHONPATH` | Python이 모듈을 찾을 프로젝트 경로 목록 |
| `*_HOST_PORT` | 호스트에서 Jupyter에 접속할 포트 |

---

## 7. 포트 설계 기준

JupyterLab 포함 프로필의 컨테이너 포트는 `8888`입니다. 호스트에서 접속할 포트는 `.env`에서 지정합니다.

```yaml
ports:
  - "${WSL_NVIDIA_CUDA_HOST_PORT}:8888"
```

WSL CUDA의 예제 값은 `8892`입니다. Compose 파일에 고정값을 두지 않으므로 다른 포트를 쓰려면 `.env`의 값을 바꿉니다.

두 PyTorch Jupyter 프로필은 같은 `PYTORCH_XPU_HOST_PORT`를 사용합니다. 동시에 실행하려면 두 실행에서 서로 다른 호스트 포트를 지정합니다.

---

## 8. Dockerfile의 Jupyter 시작 명령

Jupyter 이미지는 기본 사용자 `dev`로 `jupyter lab`을 실행합니다. 토큰 인증은 기본값을 유지합니다.

```dockerfile
EXPOSE 8888
ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser"]
```

직접 Compose로 띄운 경우 `docker compose logs`에서 토큰이 포함된 URL을 확인합니다. 로그에 표시된 토큰을 사용하되 접속 주소의 포트는 3절에 나온 호스트 포트로 바꿉니다.

---

## 9. Dev Container에서 Jupyter 실행

Jupyter 프로필은 `overrideCommand: false`로 이미지의 시작 명령을 유지합니다. `postStartCommand`는 드라이브 링크만 만들고 Jupyter를 다시 실행하지 않습니다.

```json
{
  "overrideCommand": false,
  "postStartCommand": ["sh", "-c", "ln -s /home/drive /home/workspace/drive || true"],
  "forwardPorts": [8888]
}
```

직접 Compose로 시작하든 VS Code에서 열든, 같은 컨테이너에서는 JupyterLab이 한 번만 실행됩니다.

---

## 10. 저장소 클론

```bash
git clone git@github.com:withlionbuddha/deep-learning-dev-env.git
cd deep-learning-dev-env
```

---

## 11. VS Code Dev Container 실행

저장소 루트에서 VS Code 명령 팔레트의 **Dev Containers: Reopen in Container**를 실행하고 필요한 구성을 선택합니다. JupyterLab을 쓰려면 다음 설정 중 하나를 선택합니다.

- WSL Intel TensorFlow XPU: [`wsl-intel-tensorflow-jupyter`](.devcontainer/wsl-intel-tensorflow-jupyter/devcontainer.json)
- WSL Intel PyTorch XPU: [`wsl-intel-pytorch-jupyter`](.devcontainer/wsl-intel-pytorch-jupyter/devcontainer.json)
- WSL Intel Iris Xe 2.8 PyTorch XPU: [`wsl-intel-irisxe-2.8-pytorch-jupyter`](.devcontainer/wsl-intel-irisxe-2.8-pytorch-jupyter/devcontainer.json)
- WSL Intel OpenVINO: [`wsl-intel-openvino-jupyter`](.devcontainer/wsl-intel-openvino-jupyter/devcontainer.json)
- WSL NVIDIA CUDA: [`wsl-intel-nvidia-cuda`](.devcontainer/wsl-intel-nvidia-cuda/devcontainer.json)
- Linux NVIDIA CUDA: [`linux-intel-nvidia-cuda`](.devcontainer/linux-intel-nvidia-cuda/devcontainer.json)

이미 열어 둔 Dev Container라면 **Dev Containers: Rebuild Container**로 변경 사항을 적용합니다.

---

## 12. Docker Compose 직접 실행

저장소 루트에서 6절의 `.env`를 준비한 뒤 실행합니다. 아래는 WSL NVIDIA CUDA 예시입니다. 다른 Jupyter 환경은 3절 표의 파일명과 프로필을 그대로 사용합니다.

```bash
docker compose -f docker-compose-wsl-intel-nvidia-cuda.yml --profile wsl-nvidia-cuda config
docker compose -f docker-compose-wsl-intel-nvidia-cuda.yml --profile wsl-nvidia-cuda up -d --build
docker compose -f docker-compose-wsl-intel-nvidia-cuda.yml --profile wsl-nvidia-cuda logs intel-nvidia-cuda-dev
```

예제 값을 사용했다면 `http://localhost:8892`를 열고 로그에 나온 토큰을 입력합니다.

Jupyter 없이 Intel Level Zero XPU 환경을 실행하려면 다음 명령을 사용합니다.

```bash
docker compose -f docker-compose-wsl-intel-levelzero-xpu.yml --profile wsl-intel-levelzero-xpu up -d --build
```

---

## 13. Python 설치 기준

이 저장소는 `python:3.10-slim-bookworm` 이미지를 기준으로 합니다.

권장 Python 경로:

```text
/usr/local/bin/python
```

Python 패키지는 다음 형식으로 설치하는 것을 권장합니다.

```bash
python -m pip install --no-cache-dir <package-name>
```

`pip install`만 사용하는 방식은 피하는 것이 좋습니다. 컨테이너에 Debian 패키지 기반 Python이 함께 설치된 경우 `pip`, `pip3`, `python`, `python3`가 서로 다른 Python 환경을 가리킬 수 있기 때문입니다.

확인 명령:

```bash
which python
python --version
python -c "import sys; print(sys.executable)"
python -m pip --version
```

---

## 14. Jupyter Kernel 선택

노트북에서 Kernel을 선택할 때는 작업에 사용할 Python 환경을 선택합니다.

NVIDIA CUDA 이미지에서는 **Python (PyTorch CUDA)** 또는 **Python (TensorFlow CUDA)**를 선택합니다. 두 커널은 이미지에 등록되어 있으며, 각각 독립된 CUDA 런타임과 cuDNN을 사용합니다.

아래는 가상환경을 별도로 사용하지 않고 해당 경로에 Python이 설치된 이미지의 예시입니다.

```text
/usr/local/bin/python
```

커널이 보이지 않으면 컨테이너 터미널에서 다음 명령을 실행합니다.

```bash
python -m ipykernel install --user --name python310-dev --display-name "Python 3.10 Dev"
```

---

## 15. VS Code 확장

Dev Container 내부에서 Python/Jupyter 사용을 위해 다음 확장을 권장합니다.

```json
{
  "customizations": {
    "vscode": {
      "extensions": [
        "ms-python.python",
        "ms-python.vscode-pylance",
        "ms-toolsai.jupyter",
        "ms-toolsai.jupyter-keymap",
        "ms-toolsai.jupyter-renderers",
        "ms-azuretools.vscode-docker"
      ],
      "settings": {
        "python.defaultInterpreterPath": "/usr/local/bin/python"
      }
    }
  }
}
```

Kernel 선택 시 다음 메시지가 표시될 수 있습니다.

```text
Install / Enable suggested Python Jupyter extension
```

이 경우 Dev Container 내부 VS Code Server에 Python/Jupyter 확장이 없거나 비활성화된 상태입니다.

---

## 16. WSL NVIDIA GPU 설정

WSL 2 + Docker Desktop + NVIDIA GPU 환경에서는 NVIDIA CUDA 기준으로 설정합니다.

권장 compose 설정:

```yaml
environment:
  NVIDIA_VISIBLE_DEVICES: all
  NVIDIA_DRIVER_CAPABILITIES: compute,utility
  PYTHONUNBUFFERED: "1"

deploy:
  resources:
    reservations:
      devices:
        - driver: nvidia
          count: all
          capabilities: [gpu]
```

NVIDIA CUDA 목적이면 보통 다음 설정은 필요하지 않습니다.

```yaml
devices:
  - /dev/dxg:/dev/dxg

volumes:
  - type: bind
    source: /usr/lib/wsl
    target: /usr/lib/wsl
    read_only: true

environment:
  LD_LIBRARY_PATH: "/usr/lib/wsl/lib"
```

위 설정은 Intel XPU, OpenCL, Level Zero, DirectML 계열 실험에서 필요할 수 있습니다.

---

## 17. Intel XPU 설정

Intel XPU 환경에서는 WSL GPU 장치와 라이브러리 경로가 필요할 수 있습니다.

```yaml
devices:
  - /dev/dxg:/dev/dxg

volumes:
  - type: bind
    source: /usr/lib/wsl
    target: /usr/lib/wsl
    read_only: true

environment:
  LD_LIBRARY_PATH: "/usr/lib/wsl/lib"
```

Intel oneAPI/SYCL runtime이 필요한 경우 다음 오류가 발생할 수 있습니다.

```text
NotFoundError: libsycl.so.8: cannot open shared object file
NotFoundError: libimf.so: cannot open shared object file
```

확인 명령:

```bash
find /opt/intel -name "libsycl.so*" 2>/dev/null
find /opt/intel -name "libimf.so*" 2>/dev/null
ldconfig -p | grep libsycl
ldconfig -p | grep libimf
```

---

## 18. GPU 확인 명령

### NVIDIA GPU

호스트 또는 WSL에서 확인:

```bash
nvidia-smi
```

Docker GPU 확인:

```bash
docker run --rm --gpus all nvidia/cuda:12.5.0-base-ubuntu22.04 nvidia-smi
```

CUDA 이미지를 다시 빌드한 뒤 컨테이너 터미널에서 각 가상환경의 Python으로 GPU 인식을 확인합니다. 기본 `python`에는 PyTorch와 TensorFlow가 설치되어 있지 않습니다.

```bash
"$PYTORCH_VENV/bin/python" -c 'import torch; print(torch.__version__); print(torch.cuda.is_available())'
"$TENSORFLOW_VENV/bin/python" -c 'import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices("GPU"))'
```

PyTorch는 `True`, TensorFlow는 비어 있지 않은 GPU 목록이 나오는지 확인합니다. 이 명령은 GPU 인식만 확인하며, 실제 연산이나 두 프로세스의 동시 실행을 검증하지는 않습니다.

### Intel XPU

```bash
clinfo
```

PyTorch XPU 확인:

```bash
python -c "import torch; print(torch.__version__); print(torch.xpu.is_available())"
```

TensorFlow 확인:

```bash
python -c "import tensorflow as tf; print(tf.__version__)"
```

---

## 19. 포트 충돌 해결

다음 오류가 발생할 수 있습니다.

```text
Bind for 0.0.0.0:8889 failed: port is already allocated
```

실행 중인 컨테이너와 포트를 확인합니다.

```bash
docker ps --format "table {{.Names}}\t{{.Ports}}"
```

기존 컨테이너 중지:

```bash
docker stop <container-name>
```

또는 .env 파일의 host port를 변경합니다. 

---

## 20. Docker / WSL 디스크 공간 문제

다음 오류가 발생할 수 있습니다.

```text
No space left on device
OSError: [Errno 5] Input/output error
```

Docker 사용량 확인:

```bash
docker system df
```

WSL 디스크 확인:

```bash
wsl -d docker-desktop -e df -h
```

정리:

```bash
docker builder prune -a
docker image prune -a
docker container prune
```

사용하지 않는 volume까지 정리할 경우:

```bash
docker volume prune
```

중요 데이터가 Docker volume에 저장되어 있다면 삭제 전 확인이 필요합니다.

---

## 21. Docker Desktop WSL Disk 이동 시 주의
Docker Desktop의 WSL Disk 용량이 초과될경우 Docker Desktop>Settings>Resources> Disk image location 메뉴에서 다른 disk를 지정하여 docker_data.vhdx 이동이 가능하며,
Docker Desktop의 `docker_data.vhdx` 이동 중 다음 오류가 발생할 수 있습니다.

```text
The process cannot access the file because it is being used by another process.
```

해결 순서:

```text
1. VS Code Dev Container 창 닫기
2. 실행 중인 컨테이너 중지
3. Docker Desktop 종료
4. wsl --shutdown 실행
5. Docker Desktop 재실행
6. Disk image location 이동 재시도
```

PowerShell 예시:

```powershell
docker ps -q | ForEach-Object { docker stop $_ }
wsl --shutdown
```

---

## 22. wsl + intel xpu에서 numpy를 위한 설정.

```
### 설정 목적

NumPy의 모든 연산이 멀티스레드로 실행되는 것은 아니지만, 행렬 곱셈, 선형대수 연산, 일부 Pandas/Scikit-learn 연산은 내부적으로 OpenBLAS, Intel oneMKL, OpenMP, NumExpr 같은 수치 연산 라이브러리를 사용할 수 있다.

스레드 수를 제한하는 목적은 다음과 같다.

* 과도한 CPU 점유 방지
* Docker Desktop, VS Code, Jupyter Notebook 동시 실행 시 시스템 응답성 유지
* 노트북 CPU의 발열 및 전력 제한으로 인한 성능 저하 완화
* OpenBLAS/MKL/NumExpr의 중첩 병렬화로 인한 비효율 감소
* 실습 환경에서 재현 가능한 실행 성능 확보

```

### 각 환경 변수 의미

| 환경 변수                  | 의미                              |
| ---------------------- | ------------------------------- |
| `OMP_NUM_THREADS`      | OpenMP 기반 병렬 연산에서 사용할 최대 스레드 수  |
| `OPENBLAS_NUM_THREADS` | OpenBLAS가 사용할 최대 스레드 수          |
| `MKL_NUM_THREADS`      | Intel oneMKL이 사용할 최대 스레드 수      |
| `NUMEXPR_NUM_THREADS`  | NumExpr가 배열 수식 계산에 사용할 최대 스레드 수 |

### 권장값

ex)
Name : 12th Gen Intel(R) Core(TM) i7-1260P
NumberOfCores : 12
NumberOfLogicalProcessors : 16

WSL CPU 할당 설정
Windows의 다음 위치에 .wslconfig 파일을 생성한다.
C:\Users\사용자이름\.wslconfig

[wsl2]
processors=6
memory=8GB
swap=2GB

설정 후 WSL을 재시작한다.
wsl --shutdown
이 설정은 WSL 전체가 사용할 수 있는 CPU와 메모리 상한을 정한다.
```


docker-compose의 environment 설정.
12th Gen Intel(R) Core(TM) i7-1260P의 경우, 처음에는 `4`를 권장하고, 대형 행렬 연산이 많고 발열 문제가 없다면 `6` 으로 올린다.

```docker-compose-intel-*-xpu.yml

    environment:
      OMP_NUM_THREADS: "4"
      OPENBLAS_NUM_THREADS: "4"
      MKL_NUM_THREADS: "4"
      NUMEXPR_NUM_THREADS: "4"
```

단, 논리 프로세서 수가 충분하더라도 스레드 수를 무조건 높이는 것이 항상 빠른 것은 아니다. 스레드가 많아지면 컨텍스트 전환, 메모리 대역폭 병목, 발열, 전력 제한이 발생할 수 있다.

### 패키지 설치 예시

스레드 설정 확인을 위해 `threadpoolctl`을 함께 설치한다.

```dockerfile
RUN python -m pip install --user --no-cache-dir \
    threadpoolctl
```
### 실행 로그에서 기대 출력


확인해야 할 항목은 다음과 같다.

* NumPy가 OpenBLAS 기반인지 MKL 기반인지
* 실제 적용된 `num_threads` 값
* Jupyter 커널 재시작 후에도 환경 변수가 유지되는지

### 주의사항

`pip install numpy`로 설치된 NumPy가 OpenBLAS를 사용하는지, MKL을 사용하는지는 이미지와 플랫폼에 따라 달라질 수 있다. 따라서 Dockerfile 설정 후 `np.show_config()`와 `threadpool_info()`로 실제 백엔드를 확인해야 한다.
이 설정은 NumPy의 연산 알고리즘을 변경하는 것이 아니라, 내부 병렬 연산에서 사용할 CPU 스레드 수를 제한하여 실행 환경에 맞게 성능을 안정화하는 설정이다.

## 23. 연산 라이브러리 성능 개선과 측정.

### 성능 측정
```
AI_COMPUTE_BENCHMARK_PATH 환경변수를 추가하여 AI compute environments (including Docker, WSL, Intel XPU, OpenBLAS, oneMKL, TensorFlow, PyTorch, and NVIDIA CUDA, Numpy)의 성능을 측정할수 있습니다.

.env 에 환경변수를 추가
  AI_COMPUTE_BENCHMARK_PATH=/mnt/host/f/deeplearningspace/ai-compute-benchmark

github source repository 
   git@github.com:withlionbuddha/ai-compute-benchmark.git
```

## 맺음말

이 저장소는 운영 배포용 이미지가 아니라 학습, 실험, 개발 환경 재현을 위한 Dev Container 구성입니다.

딥러닝 프레임워크와 GPU/XPU 런타임은 버전 충돌이 자주 발생할 수 있으므로 TensorFlow, PyTorch, OpenVINO, CUDA 환경을 목적별 compose 파일과 Dev Container 설정으로 분리하는 방식을 사용합니다.
