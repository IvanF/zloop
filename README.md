# zloop — Audio Track Drum Machine v0.1

Open source audio step sequencer with a dark industrial / retro-electronic UI.
Built in Python with PyQt6 and numpy, it plays back 16-step patterns across up to
32 tracks using a real-time ALSA mix thread.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PyQt6](https://img.shields.io/badge/GUI-PyQt6-green.svg)](https://www.riverbankcomputing.com/software/pyqt/)

![ZLoop](https://raw.githubusercontent.com/IvanF/zloop/refs/heads/main/zloop-logo.jpeg)


## Содержание

- [О проекте](#о-проекте)
- [Стек](#стек)
- [Возможности](#возможности)
- [Установка](#установка)
- [Запуск](#запуск)
- [Использование](#использование)
- [Создатель](#создатель)
- [Вклад в проект](#вклад-в-проект)
- [Лицензия](#лицензия)
- [Авторские права](#авторские-права)

## О проекте

`zloop` — шаговый секвенсор аудиодорожек в стиле ReBirth. Поддерживает до 32
дорожек, каждая из которых может работать в режиме WAV-семплера или TB-303
синтезатора. Разработан как открытый проект для любителей электронной музыки и
распространяется под лицензией MIT.

## Стек

- Python 3.10+
- PyQt6 (GUI)
- numpy (смешивание и ресемплинг аудио)
- ALSA через `aplay` (alsa-utils) для низколатентного воспроизведения — работает
  на любой системе с ALSA; PulseAudio/PipeWire не требуются

## Возможности (v0.1)

- Тёмный промышленный / ретро-электронный интерфейс
- Мастер-панель: BPM (60–200), Play / Stop / Loop, Test tone, индикатор текущего шага
- До 32 дорожек с вертикальной прокруткой
- На дорожку: загрузка WAV (16/24-бит, 44.1/48 кГц), имя, Mute (эксклюзивный Solo),
  Громкость (логарифмическая дБ), Пан (равная мощность), Preview, 16-шаговая сетка
- Реальное время смешивания (ALSA/aplay бэкенд) — GUI не блокируется
- Тайминг секвенсора: `interval_ms = (60 / BPM) * (4 / resolution)`

## Установка

```bash
# Клонируйте репозиторий
git clone https://github.com/IvanF/zloop.git
cd zloop

# Создайте виртуальное окружение
python3 -m venv .venv
source .venv/bin/activate

# Установите зависимости
pip install -r requirements.txt

# ALSA (предinstallирован на Ubuntu)
sudo apt install -y alsa-utils
```

## Запуск

```bash
python3 main.py
```

## Использование

1. Нажмите **Play** для запуска секвенсора.
2. Настройте BPM на мастер-панели.
3. Загрузите WAV-семпл на любую из 32 дорожек (кнопка **Load WAV**).
4. Переключите дорожку в режим **TB-303** для использования синтезатора.
5. Программируйте 16-шаговые паттерны, включайте/выключайте шаги.
6. Используйте **Mute** и **Solo** для управления дорожками.
7. Нажмите **Test** для проверки аудиовывода (880 Hz тон).

## Создатель

**Ivan Feofilaktov**  
Email: ivan@feofilaktov.ru  
GitHub: https://github.com/IvanF

Проект разработан и поддерживается Иваном Феофилактовым. Распространяется как
открытое программное обеспечение.

## Вклад в проект

Приветствуются любые вклады! Пожалуйста, ознакомьтесь с
[Руководством по contributingu](CONTRIBUTING.md) перед отправкой пул-реквестов.

Основные правила:

- Создавайте issue для обсуждения больших изменений перед Pull Request
- Следуйте существующему стилю кода
- Убедитесь, что код компилируется (`python3 -m py_compile *.py ui/*.py`)
- Добавляйте копирайт `# Copyright (c) 2024 Ivan Feofilaktov <ivan@feofilaktov.ru>`
  в каждый новый файл

## Лицензия

Распространяется под лицензией MIT. См. файл [LICENSE](LICENSE).

## Авторские права

Copyright (c) 2024 Ivan Feofilaktov <ivan@feofilaktov.ru>

Все права защищены. Распространение и использование разрешены на условиях
лицензии MIT.
