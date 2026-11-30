# Дополнительные окружения для SAASBO и HEBO

## SAASBO

На Windows в окружении проекта `ttgp` проверены Python 3.12.16, BoTorch 0.18.1,
JAX/JAXlib 0.12.1 и NumPyro 0.22.0 (CPU). Установка дополнительных зависимостей:

```powershell
python -m pip install "jax==0.12.1" "numpyro==0.22.0"
```

Проверено обучение `SaasFullyBayesianSingleTaskGP` через `fit_fully_bayesian_model_nuts`
на небольшой синтетической задаче и вычисление posterior. Это smoke-test с очень короткой
цепью, не настройка для исследовательского сравнения.

## HEBO

HEBO 0.3.6 требует NumPy < 1.25 и pymoo 0.6.0. Его нельзя без конфликта поставить в
проверенный `ttgp` с Python 3.12, NumPy 2 и JAX. Для него создано отдельное окружение
Python 3.10.22, NumPy 1.24.4, HEBO 0.3.6, pymoo 0.6.0 и GPy 1.13.2. Установка:

```powershell
python -m pip install "HEBO==0.3.6" "GPy==1.13.2"
```

В этом окружении `pip check` прошёл; на двухмерной тестовой функции выполнены четыре
начальных и два последующих шага HEBO. Окружения запускаются отдельными процессами.
При повторном создании окружения версии остальных зависимостей следует зафиксировать и
проверить заново; два пакета выше сами по себе не являются полным lock-файлом.

## Запуск одного сравнения

Сначала зафиксируйте протокол: задачи, бюджеты, сиды, настройки SAAS и критерии анализа.
Приведённые команды — технический пример для Windows/PowerShell, а не заранее
зарегистрированное исследование. Пути интерпретаторов соответствуют текущему компьютеру;
для другого компьютера задайте свои. Выполнять из корня репозитория:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
$env:JAX_PLATFORMS = 'cpu'
$tt = 'C:\Users\artem\conda\anaconda3\envs\ttgp\python.exe'
$hebo = 'C:\Users\artem\TT_vs_GP\hebo_env\python.exe'
$dir = 'results/new_runs/example'

# Один общий дизайн для всех методов, записать один раз.
& $tt experiments/run_baseline.py prepare --problem ackley10 --seed 0 --n-init 20 --output "$dir/design.json"
& $tt experiments/run_baseline.py run --design "$dir/design.json" --method tt_tr --budget 150 --output "$dir/tt_tr.json"
& $tt experiments/run_baseline.py run --design "$dir/design.json" --method bt_turbo --budget 150 --output "$dir/bt_turbo.json"
& $tt experiments/run_baseline.py run --design "$dir/design.json" --method bt_logei --budget 150 --output "$dir/bt_logei.json"
& $tt experiments/run_baseline.py run --design "$dir/design.json" --method saasbo --budget 150 --output "$dir/saasbo.json"
& $hebo experiments/run_baseline.py run --design "$dir/design.json" --method hebo --budget 150 --output "$dir/hebo.json"
```

Допустимые задачи перечислены в `python experiments/run_baseline.py prepare --help`.
Каждый метод запускается отдельно, результат записывается по завершении и не перезаписывает
существующий файл. При прерывании незавершённый прогон нужно запускать целиком повторно.
Хранятся все точки и значения функции, времена, версии пакетов и SHA-256 исходных файлов.
Старая серия E14 не изменяется. Целесообразно сначала запустить короткий пилот: полная
MCMC-версия SAASBO может занимать существенно больше времени остальных методов.

SAAS по умолчанию использует 512 шагов прогрева, 256 сэмплов и thinning 16 на каждой
итерации. Для технической проверки можно задать `--saas-warmup 4 --saas-samples 4
--saas-thinning 1 --saas-max-tree-depth 3`, но такие параметры не годятся для научного
сравнения. Они сохраняются в JSON. О прикладных задачах и пакетном запуске см.
[applied_experiments.md](applied_experiments.md); агрегирование новой серии остаётся следующим этапом.

## Проверка тестов на Windows

При совместной загрузке JAX/NumPy и PyTorch настройки численных библиотек важны и для
тестов: без `MKL_THREADING_LAYER=SEQUENTIAL` в этом окружении наблюдался конфликт OpenMP
или ошибка загрузки `torch\\lib\\shm.dll`. В активированном окружении `ttgp`:

```powershell
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -m unittest discover -s tests -v
```

Тест официального LassoBench выполняется отдельно в подготовленном `lasso_env` с
переменными `LASSOBENCH_ROOT` и `LIBSVMDATA_HOME`; при их отсутствии он пропускается.
