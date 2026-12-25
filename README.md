# Найт-Сити · Таро

Фанатская колода по **Cyberpunk 2077**. Все 78 карт с русскими названиями, общей рубашкой и готовыми макетами для двусторонней печати. Размер карты после резки — **69 × 120 мм**.

**[Скачать колоду](https://github.com/AdamCage/cyberpunk-ai-tarot/releases/tag/v1.0.0)** · [Посмотреть все 78 карт](https://github.com/AdamCage/cyberpunk-ai-tarot/releases/download/v1.0.0/all_cards.jpg) · [Как печатать](docs/print.md)

[![Все 78 карт в порядке колоды. Старшие арканы, Кубки, Мечи, Жезлы и Пентакли](docs/images/deck.jpg)](https://github.com/AdamCage/cyberpunk-ai-tarot/releases/download/v1.0.0/all_cards.jpg)

## Выбрать файл

| Задача | Скачать | Что внутри |
| --- | --- | --- |
| Проверить принтер | [Проба A4](https://github.com/AdamCage/cyberpunk-ai-tarot/releases/download/v1.0.0/test-A4.pdf) · 17 МБ | Один двусторонний лист с четырьмя картами, шкалой 50 мм и мишенями совмещения |
| Распечатать дома | [Колода на A4](https://github.com/AdamCage/cyberpunk-ai-tarot/releases/download/v1.0.0/deck-A4.pdf) · 264 МБ | 20 двусторонних листов с метками реза |
| Заказать печать | [Постраничный PDF](https://github.com/AdamCage/cyberpunk-ai-tarot/releases/download/v1.0.0/deck-69x120.pdf) · 264 МБ | 156 страниц, лицо и рубашка по очереди, вылеты по 2 мм |
| Сделать свою раскладку | [PNG с вылетами](https://github.com/AdamCage/cyberpunk-ai-tarot/releases/download/v1.0.0/cards-73x124.zip) · 196 МБ | 78 лиц и общая рубашка, 1314 × 2232 пикселя, sRGB |
| Смотреть карты по одной | [PNG без вылетов](https://github.com/AdamCage/cyberpunk-ai-tarot/releases/download/v1.0.0/deck-78.zip) · 190 МБ | 78 лиц в рамках, 1163 × 2028 пикселей |
| Рассмотреть всю колоду | [Постер](https://github.com/AdamCage/cyberpunk-ai-tarot/releases/download/v1.0.0/fronts-78-hq.jpg) · 134 МБ | Все карты в шесть рядов, 17 730 × 13 788 пикселей |

Для домашней печати начните с пробы. Выберите **масштаб 100 %**, книжную ориентацию и **переворот по длинной стороне**. Проверьте линейкой длину шкалы и посмотрите на просвет, совпадают ли мишени. Если всё совпало, печатайте основной PDF с теми же настройками.

[Инструкция для дома и типографии](docs/print.md) · [Рубашка PNG](https://github.com/AdamCage/cyberpunk-ai-tarot/releases/download/v1.0.0/back.png) · [Контрольные суммы SHA-256](https://github.com/AdamCage/cyberpunk-ai-tarot/releases/download/v1.0.0/SHA256SUMS.txt)

## Из чего собрана колода

**38 игровых иллюстраций** — 22 старших аркана и 16 придворных карт. **40 новых иллюстраций** дополняют каждую масть от туза до десятки. Сюжеты опираются на символы Таро Райдера — Уэйта — Смит. В Найт-Сити эти символы появляются в уличных сценах, корпоративных ритуалах и киберпространстве.

Для новых карт использовалась **FLUX 3 Klein Base** с LoRA ранга 32. В обучение вошли 33 пары классических карт и игровых иллюстраций. Ещё [пять карт](data/train_holdout.json) оставили для оценки модели. Для финальной серии выбран чекпоинт на 7000 шагах. Сюжеты и варианты каждой карты отбирались вручную. В [списке карт](config/deck-v1.json) сохранены названия сцен, выбранные варианты и контрольные суммы изображений.

[![Девятка Жезлов «Тишина после баса» и рубашка после резки](docs/images/preview.jpg)](https://github.com/AdamCage/cyberpunk-ai-tarot/releases/download/v1.0.0/preview.jpg)

## Собрать печатные файлы

Понадобятся [uv](https://docs.astral.sh/uv/) и [архив лицевых сторон](https://github.com/AdamCage/cyberpunk-ai-tarot/releases/download/v1.0.0/deck-78.zip). Поместите `deck-78.zip` в корень проекта и выполните команды ниже. Зависимости установятся автоматически. Для сборки достаточно CPU.

```sh
uv run scripts/print_deck.py --archive deck-78.zip
uv run scripts/print_deck.py --archive deck-78.zip --check
```

Первая команда создаёт три PDF в `output/pdf/`, печатные PNG, ZIP и манифест в `output/print/`. Вторая сверяет порядок карт, размеры, пиксели, вылеты, метки реза и расположение сторон.

## Код и данные

- [Состав колоды](data/deck.jsonl) и [исходные игровые иллюстрации](data/originals)
- [Подготовка обучающих пар](scripts/build_train_edit_v3.py) и [конфигурация LoRA](config/train_flux3_edit_v3.yaml)
- [Генерация через AI Toolkit и ComfyUI](generate_cards_flux3.py) и [схема с несколькими референсами](workflows/flux3_multiref.json)
- [Вёрстка PDF](scripts/print_pdf.py) и [проверка макетов](scripts/check_print_pdf.py)
- [Ранняя версия на FLUX.1 — English documentation](docs/legacy-flux1.md)

<details>
<summary>Проверить код FLUX 3 и подготовить данные</summary>

Проверка логики генерации и сборка тестового запроса работают без GPU и запущенного сервера.

```sh
uv run generate_cards_flux3.py --self-check
uv run generate_cards_flux3.py --brief scripts/fixtures/flux3_brief_dry.json --dry-run
```

Следующие команды загружают 78 классических карт 1910 года с Wikimedia Commons, готовят подписи, собирают 33 обучающие пары и проверяют их. При повторном запуске скрипты пересоздают каталоги `data/train_v2/` и `data/train_edit_v3/`. Для печати этот шаг можно пропустить.

```sh
uv run scripts/download_classic_rws.py
uv run scripts/build_train_v2.py
uv run scripts/build_train_edit_v3.py
uv run scripts/build_train_edit_v3.py --check
```

Обучение и генерация выполнялись на Windows с RTX 4080 и 16 ГБ видеопамяти. [Планы обучения](config/train_flux3_stops.yaml) фиксируют отдельные этапы эксперимента. Для продолжения до 4000 шагов нужен сохранённый шаг 1400, для следующего этапа — шаг 4000. Веса, промежуточные генерации и локальная история отбора в релиз не входят.

</details>

---

Неофициальный фанатский проект. Cyberpunk 2077 и оригинальные игровые иллюстрации принадлежат CD PROJEKT RED. Для подписей использован шрифт Russo One.

**English** · A complete 78-card Cyberpunk 2077 fan tarot deck with Russian titles. [Download the print files](https://github.com/AdamCage/cyberpunk-ai-tarot/releases/tag/v1.0.0) or [browse all cards](https://github.com/AdamCage/cyberpunk-ai-tarot/releases/download/v1.0.0/all_cards.jpg). For A4 duplex printing, use actual size (100%) and flip on the long edge.
