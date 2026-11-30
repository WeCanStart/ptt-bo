# Дополнительные прикладные эксперименты

План сформулирован после изучения пилота и доступности данных. Серия исследовательская,
не является независимой подтверждающей проверкой. Все оценки считаются на CPU.

## Официальный LassoBench и медный кластер

- `lassobench_diabetes`, `lassobench_breast`: официальный `RealBenchmark` из
  [LassoBench](https://github.com/ksehic/LassoBench), ревизия `cb9702e`; 8 и 10 весов
  соответственно. Вход $[0,1]^d$ линейно переводится в ожидаемый авторами $[-1,1]^d$;
  оптимизируется оригинальный 5-fold CV loss. Исходные данные LIBSVM загружены с
  официального сайта, тестовая метрика берётся из `RealBenchmark.test` только после выбора.
  Это иные наборы и другой протокол, чем в собственных `lasso_diabetes/lasso_breast`.
- `cu6_emt`: 6 атомов меди, первый зафиксирован в начале координат, 15 координат остальных
  ограничены кубом $[-3,3]$ Å. Энергия ASE EMT в эВ; расстояния менее 0.8 Å получают
  явно заданный штраф. Это приближённый эмпирический потенциал, а не DFT, и штраф меняет
  целевую функцию вне допустимой области. Данный тест не заменяет модель научной группы.
- Методы: TR-PTT, TuRBO, LogEI, SAASBO, HEBO, random. Пять сидов 0--4, общий начальный
  дизайн 8 точек, бюджет 20; после всех оптимизаций отдельно оценивается тест LassoBench.
  Для LassoBench все алгоритмы используют общий процесс оценки в отдельном окружении.
  Серия начата с одним рабочим процессом и затем возобновлена с двумя; время отдельных
  прогонов зависит от параллельной нагрузки основной серии.

На исходном компьютере окружения и данные подготовлены в соседних каталогах. Пример
повторного запуска в новый каталог из корня репозитория (долгая CPU-серия):

```powershell
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PATH = 'C:\Users\artem\conda\anaconda3\envs\ttgp;C:\Users\artem\conda\anaconda3\envs\ttgp\Library\bin;' + $env:PATH
$tt = 'C:\Users\artem\conda\anaconda3\envs\ttgp\python.exe'
$hebo = 'C:\Users\artem\TT_vs_GP\hebo_env\python.exe'
$lasso = 'C:\Users\artem\TT_vs_GP\lasso_env\Scripts\python.exe'
$refs = 'C:\Users\artem\TT_vs_GP\references'
& $tt experiments/run_applied_batch.py --output results/new_runs/additional-repeat `
  --hebo-python $hebo --lasso-python $lasso --olympus "$refs\olympus" `
  --lassobench-root "$refs\LassoBench" --libsvm-home "$refs\libsvm_data" `
  --problems cu6_emt,lassobench_diabetes,lassobench_breast --pools= `
  --seeds 0,1,2,3,4 --n-init 8 --budget 20 --workers 2
& $tt experiments/audit_applied_batch.py results/new_runs/additional-repeat
```

Для переноса нужны отдельное совместимое окружение HEBO, окружение оценщика
LassoBench (использовались celer 0.7.4, sparse-ho и libsvmdata 0.5), исходники
LassoBench и данные LIBSVM; ASE 3.29.0 находится в `ttgp`. Два локальных сырых
файла и их SHA-256 записаны в манифесте результатов. Пути выше являются примером
для исходной машины, а не частью опубликованных данных.

## NAS-Bench-101: операции на фиксированной цепи

Данные: официальная таблица `nasbench_only108.tfrecord` из
[NAS-Bench-101](https://github.com/google-research/nasbench), SHA-256
`4c39c3936e36a85269881d659e44e61a245babcb72cb374eacacf75d0e5f4fd1`.
Скрипт `experiments/extract_nasbench101.py` проверяет хеш и извлекает заранее заданную
цепь из 7 узлов: на пяти внутренних узлах по три операции, итого 243 допустимые
архитектуры. Для каждой архитектуры усреднены три сохранённых повторения обучения на
CIFAR-10 в течение 108 эпох. Оптимизируется средняя ошибка validation; средняя ошибка
test сохраняется только для выбранной по validation архитектуры.

Сравниваются глобальные PTT-EI, GP-EI и случайный выбор без повторений из одного и того же
конечного набора; пять сидов 0--4, общие 8 начальных архитектур, бюджет 40. Три категории
кодируются числами 0, 0.5 и 1: это вводит искусственный порядок и может влиять на обе
суррогатные модели. Поэтому эксперимент является ограниченным пилотом и не демонстрирует
корректность полноценного категориального оптимизатора. Это **NAS-Bench-101**, а не 201;
поиск топологии здесь не производится. Бюджет относится к запросам уже обученной таблицы.

```powershell
& $tt experiments/extract_nasbench101.py --input <nasbench_only108.tfrecord> --output <nasbench101_chain.csv>
& $tt experiments/run_nas_batch.py --data <nasbench101_chain.csv> --output results/new_runs/nas101 --seeds 0,1,2,3,4 --n-init 8 --budget 40
```

Манифест, SHA-256 исходного и извлечённого наборов, код, seeds и траектории сохраняются.
