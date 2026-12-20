# DLC · Assignment 1

Распакуйте архив. В Anaconda Prompt перейдите в папку с environment.yml и выполните команды

```
conda env create -f environment.yml
conda activate dlc1
jupyter lab Assignment1.ipynb
```

В ноутбуке выберите Run → Run All. Для запуска без Jupyter в том же окружении

```
python prepare.py
python benchmark.py
python report.py
```

Запускайте по порядку. Результаты в results обновляются. sample.pkl и standardized.npy создаются локально. Не подменяйте их сторонними файлами. Для просмотра готовых результатов достаточно открыть ноутбук. Тестовый запуск выполнен на Linux с Python 3.12.14 и PyTorch 2.16.0+cpu. На других версиях численные результаты, конкретные ошибки и время могут отличаться. Текст анализа относится к сохранённому запуску.

## Данные

subset.csv.gz содержит 50 000 потоков CIC-IDS2017, с нормализованными заголовками и названиями атак, именами файлов и номерами строк. Для восстановления из первоисточника распакуйте восемь CSV из [зеркала Kaggle](https://www.kaggle.com/datasets/chethuhn/network-intrusion-dataset) в data/ и запустите prepare.py. Архив SHA256 51c868a526d3ad493ca0cdd6630d9cb608b6818c19a5bb883c017bf3ad48b666.

[Canadian Institute for Cybersecurity, UNB](https://www.unb.ca/cic/datasets/ids-2017.html). I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani. Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization. ICISSP 2018.

## Защита

Проверьте правила курса по ИИ. Раскрытие участия ИИ приведено в ноутбуке. Перед сдачей самостоятельно перепроверьте результаты, укажите свои фактические действия и имена участников. Один файл сдачи на группу до двух человек, защита индивидуальная на английском. Срок в Moodle.
