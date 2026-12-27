# Обучение дисперсий в вероятностном тензорном поезде для байесовской оптимизации дискретных функций

Научная студия · Артём Хапилов · Научный руководитель — Глеб Рыжаков

На доклад отведено 5 минут, затем 2 минуты на вопросы. Расчётное время основной части — 4 минуты 40 секунд.

## Доклад

### 1. Тема

0:00–0:15. Можно ли найти максимум, если успеваем проверить только три процента вариантов? Мы исследовали, когда при выборе следующего измерения полезно знать, насколько модель уверена в прогнозе.

[experiments/synthetic_ucb.py](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/experiments/synthetic_ucb.py) · [pttbo/axis_tt.py](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/pttbo/axis_tt.py)

### 2. Выбор следующей точки

0:15–0:50. Например, мы хотим ускорить программу. Два изменения по отдельности её замедляют, а вместе могут ускорить. Как не пропустить такую комбинацию?

Возьмём два условных прогноза. У первой точки среднее выше, у второй больше неопределённость. Если к среднему прибавить одно стандартное отклонение, приоритет получит вторая точка. Главное в нашей работе — понять, стоит ли специально обучать модель оценивать этот разброс.

[experiments/synthetic_ucb.py](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/experiments/synthetic_ucb.py) · [ucb_transfer/README.md](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/ucb_transfer/README.md)

### 3. Модель и выбор измерений

0:50–1:30. Комбинации параметров образуют многомерную таблицу. Чтобы оценить одну ячейку, мы берём по одной матрице для каждого аргумента и перемножаем их. Это представление называется тензорным поездом.

Каждый элемент матрицы имеет своё среднее и дисперсию. Средние учим предсказывать измеренные значения. Дисперсии обучаем отдельно, со штрафом за чрезмерное сжатие. По цепочке передаём среднее и ковариацию. На выходе получаем два числа для выбора следующей точки. После каждого раунда уточняем модель по всем накопленным данным.

[pttbo/axis_tt.py](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/pttbo/axis_tt.py) · [experiments/synthetic_ucb.py](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/experiments/synthetic_ucb.py)

### 4. Контрольные сравнения

1:30–2:05. В каждой задаче алгоритмы начинают с одинаковых тридцати двух точек. Затем выбирают по четыре точки за раунд. При ста двадцати восьми измерениях считаем, кто нашёл точный максимум.

У одного и того же тензорного поезда отключаем бонус. Затем возвращаем его с начальными дисперсиями параметров. Разброс прогноза всё равно зависит от точки. Сравнение с обученными дисперсиями при том же весе показывает вклад обучения. Перестановка оценок проверяет, важно ли их соответствие конкретным точкам. Вес подбирали на отдельных примерах.

[experiments/synthetic_ucb.py](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/experiments/synthetic_ucb.py) · [docs/combiner_holdout_ru.md](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/docs/combiner_holdout_ru.md) · [docs/synthetic_replication_plan.md](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/docs/synthetic_replication_plan.md)

### 5. Каскад усилителей

2:05–2:45. Сначала возьмём три усилителя подряд. У первых двух есть по одной настройке, которая меняет знак сигнала и сильно его усиливает. По отдельности они дают отрицательный результат, вместе дают максимум при верно выбранной третьей настройке.

В первой серии из ста двадцати восьми каскадов выбор по среднему дал двадцать пять попаданий. С начальными дисперсиями получили шестьдесят семь, после обучения — сто двадцать шесть. В отдельной серии из пятисот двенадцати новых каскадов наш метод обошёл гауссовский процесс. Сравнение с начальными дисперсиями туда не входило.

[synthetic_ucb/summary.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/synthetic_ucb/summary.csv) · [synthetic_ucb/curves.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/synthetic_ucb/curves.csv) · [synthetic_ucb/replication_summary.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/synthetic_ucb/replication_summary.csv)

### 6. Сумматор сигналов

2:45–3:25. Второй пример — сумматор двух сигналов. Хотим усилить их сумму и уменьшить разность. Лучшая фазовая поправка зависит от обоих входных режимов. Если на каждом входе есть один усиленный режим, обучение дисперсий помогает чаще находить выгодную пару. В двухстах случаях из двухсот пятидесяти шести мы нашли максимум. С начальными дисперсиями получили сто шестьдесят семь попаданий, с гауссовским процессом — сто шестьдесят два.

Справа проверка без заранее выделенных режимов. У нас пятьдесят четыре попадания против пятидесяти семи с начальными дисперсиями. Здесь преимущество исчезло.

[preset_search/holdout.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/preset_search/holdout.csv) · [preset_search/gain.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/preset_search/gain.csv) · [preset_search/holdout_tests.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/preset_search/holdout_tests.csv) · [preset_search/gain_tests.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/preset_search/gain_tests.csv) · [docs/combiner_holdout_ru.md](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/docs/combiner_holdout_ru.md)

### 7. Сглаживание и число измерений

3:25–4:00. Теперь согласуем фазы четырёх сигналов с опорным. Близкие положения регулятора дают близкий ответ. За счёт сглаживания число попаданий выросло с восьмидесяти семи до ста двадцати четырёх.

На середине поиска сглаженный тензорный поезд с бонусом был впереди на девять попаданий. К концу оба варианта достигли одного результата. А если учесть в гауссовском процессе, что угол идёт по кругу, он находит максимум во всех случаях.

[ordered_search/phase_curves.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/ordered_search/phase_curves.csv) · [ordered_search/phase_summary.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/ordered_search/phase_summary.csv) · [ordered_search/README.md](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/ordered_search/README.md)

### 8. Вывод

4:00–4:40. Наконец, мы попробовали перенести большой вес на реальные измерения времени работы пяти программ. На каждой программе поиск по среднему оказался ближе к лучшему результату. Например, на видеокодеке VP9 он нашёл самую быструю конфигурацию в семи наборах из шестнадцати, а при весе десять не нашёл ни в одном.

Обучение дисперсий может помочь заметить редкое выгодное сочетание. Но на новой задаче стоит при равном бюджете сравнить выбор по среднему, бонус с начальными дисперсиями и бонус после их обучения. Спасибо.

[ucb_transfer/summary.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/ucb_transfer/summary.csv) · [ordered_search/phase_summary.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/ordered_search/phase_summary.csv) · [synthetic_ucb/summary.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/synthetic_ucb/summary.csv) · [preset_search/holdout.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/preset_search/holdout.csv) · [preset_search/gain.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/preset_search/gain.csv)

## Ответы на вопросы

### 9. Сумматор

При вопросе о физической постановке. В идеальном сумматоре мощности двух выходов в сумме равны сумме входных мощностей. Мы сознательно задали больший штраф за разностный выход. Первая формула получается раскрытием квадратов. Положение третьего регулятора сдвигает относительную фазу. Если сменить режим одного входа, изменится и лучшая фазовая поправка. Алгоритму доступны только номера и измеренная полезность. Это вычислительный опыт без аппаратных измерений.

[docs/combiner_holdout_ru.md](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/docs/combiner_holdout_ru.md) · [experiments/preset_search.py](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/experiments/preset_search.py)

### 10. Обучение

Каждый элемент ядра независимо описываем гауссовским распределением. При умножении срезов передаём всю ковариационную матрицу промежуточного вектора. Моменты точны при этом предположении об элементах. Штраф удерживает дисперсии от схлопывания. Мы не восстанавливаем полный байесовский апостериорный закон. Обучение идёт по всем накопленным наблюдениям. При одинаковой истории средние у двух вариантов совпадают.

[pttbo/axis_tt.py](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/pttbo/axis_tt.py) · [experiments/synthetic_ucb.py](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/experiments/synthetic_ucb.py)

### 11. Отбор задачи

Первый опыт нужен для отбора. Первая строка относится к последовательной производственной линии, вторая к тяге двух двигателей, третья к согласованию цепи, две последние к балансировке и поляризации. Мы искали задачу с заметной разницей между обученными и начальными дисперсиями.

[preset_search/screen.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/preset_search/screen.csv) · [experiments/preset_search.py](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/experiments/preset_search.py)

### 12. Вес неопределённости

Все три модели выбирали вес из одного набора. Примеры настройки отделены от проверки. Все три максимума по числу попаданий однозначны.

[preset_search/tune.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/preset_search/tune.csv) · [docs/combiner_holdout_ru.md](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/docs/combiner_holdout_ru.md)

### 13. Правила выбора

В основной серии вес 6 для ГП выбран по настройке, вес 4 перенесён с каскада. В строке перестановки оценки стандартного отклонения перемешаны между кандидатами. Процессорное время основного поиска по медиане составило 0,78 секунды для TT и 0,61 для ГП.

[preset_search/holdout.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/preset_search/holdout.csv) · [preset_search/gain.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/preset_search/gain.csv)

### 14. Парная статистика

Интервалы парного бутстрепа по двадцати тысячам выборок без поправки. В основной серии против начальных дисперсий интервал выигрыша от 5,9 до 19,9 процентного пункта, против ГП от 7,4 до 22,3. В дополнительной серии преимущество по попаданиям перед этими контролями не подтверждено.

[preset_search/holdout_tests.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/preset_search/holdout_tests.csv) · [preset_search/gain_tests.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/preset_search/gain_tests.csv)

### 15. Каскад

Это отдельное семейство. При фиксированной третьей настройке две отрицательные амплитуды дают максимум. В отличие от сумматора смена первой настройки пропорционально меняет все 256 значений среза. В первой серии сравнение по попаданиям с ГП с весом четыре после поправки дало p около 0,131.

[synthetic_ucb/summary.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/synthetic_ucb/summary.csv) · [experiments/synthetic_ucb.py](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/experiments/synthetic_ucb.py)

### 16. SPTT и другие методы

В работе об SPTT данные поступают извне. Мы добавили правило выбора по среднему и стандартному отклонению. В ансамбле берём разброс прогнозов четырёх TT. На сумматоре эти методы не проверялись.

[synthetic_ucb/summary.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/synthetic_ucb/summary.csv) · [experiments/synthetic_ucb.py](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/experiments/synthetic_ucb.py)

### 17. 512 вариантов каскада

Каждый каскад имеет новые коэффициенты и места смены знака. В 25 случаях только TT нашёл точный максимум, в восьми только ГП с весом четыре. После поправки Холма p равно 0,0046. Разность с выбором по одной σ по всем 512 реализациям составляет 96 попаданий. Разница в 79 относится только к сравнению с выбором по разбросу среди 450 стартов без пары.

[synthetic_ucb/replication_summary.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/synthetic_ucb/replication_summary.csv)

### 18. Плавные отклики

В первом опыте на каждом из пяти семейств использовали 24 реализации. Для роторов отбирали 4096 конфигураций из шестнадцати в степени двадцать четыре. Основным показателем был регрет. Отдельный повтор на 128 новых вариантах провели только для согласования фаз.

[ordered_search/summary.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/ordered_search/summary.csv) · [ordered_search/tests.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/ordered_search/tests.csv)

### 19. Периодичность

У регулятора фазы восемь положений. Согласуем четыре сигнала с опорным. На роторах у каждого есть собственный предпочтительный угол и поощряется близость соседей. У ГП на окружности регрет 0,0221 против 0,0213 у Tucker–TT. У обычного ГП было 0,0847.

[ordered_search/phase_summary.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/ordered_search/phase_summary.csv) · [ordered_search/rotors_summary.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/ordered_search/rotors_summary.csv)

### 20. Калибровка

Проверяем 3968 скрытых точек. В таблице медианы по реализациям. Ошибку нормируем на стандартное отклонение скрытых значений. Корреляция ранговая по Спирмену. Эта проверка относится только к задаче согласования фаз. Другие задачи приведены в приложении статьи.

[ordered_search/spread.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/ordered_search/spread.csv) · [experiments/ordered_uncertainty.py](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/experiments/ordered_uncertainty.py)

### 21. Перенос на программы

У каждой программы 16 наборов, которые могут пересекаться. VP9 и VP8 кодируют видео, Opus кодирует звук, lrzip сжимает файлы, HSQLDB работает с базой данных. Мы открываем уже измеренные времена из архива. В каждой ячейке сначала показаны попадания, затем среднее нормированное отставание, умноженное на тысячу. Лучшие варианты по программе определены постфактум.

[ucb_transfer/summary.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/ucb_transfer/summary.csv) · [ucb_transfer/README.md](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/ucb_transfer/README.md)

### 22. Базисы по осям

Здесь меняем представление данных, сохраняя те же наблюдения на старте и число запросов. Вариант axis выбирает базис отдельно для каждой оси. Чтобы увидеть вклад выбора следующей точки, сравните его с axis-greedy. В каждом столбце сначала указано число попаданий в минимум, затем среднее нормированное отставание в тысячных долях.

[ucb_transfer/summary.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/ucb_transfer/summary.csv) · [ucb_transfer/README.md](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/ucb_transfer/README.md)

### 23. Другие представления

В квантованном тензорном поезде, или QTT, каждый уровень настройки кодируется несколькими двоичными разрядами. Это меняет структуру модели при том же числе доступных конфигураций. В каждой ячейке указаны попадания в минимум и среднее нормированное отставание в тысячных долях. Результаты на этих программах уже были известны, поэтому сравнение носит исследовательский характер.

[ucb_transfer/summary.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/ucb_transfer/summary.csv) · [ucb_transfer/README.md](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/ucb_transfer/README.md)
