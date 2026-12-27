# Когда обучение дисперсий помогает найти лучшую настройку?

Научная студия · Артём Хапилов · Научный руководитель — Глеб Рыжаков

На доклад отведено 5 минут, затем 2 минуты на вопросы. Расчётное время основной части — 4 минуты 40 секунд.

### 1. Тема

0:00–0:15. Можно ли найти лучшую настройку устройства, если испытать только три процента вариантов? Я покажу, когда для этого стоит обучать модель оценивать неопределённость прогноза.

[combiner_holdout_ru.md](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/docs/combiner_holdout_ru.md)

### 2. Почему усиливать один вход невыгодно

0:15–0:55. Возьмём модель устройства, которое складывает два сигнала. Полезную мощность на одном выходе поощряем, за мощность на другом штрафуем. Нужно выбрать по режиму на каждом входе и поправку, которая согласует фазы. У каждого регулятора шестнадцать положений.

Посмотрите на таблицу. Если усилить один сигнал, полезность падает с нуля целых девяти десятых до отрицательного значения. Усилим оба и получим четырнадцать целых четыре. Как найти эту пару, если алгоритм знает только номера режимов и результаты испытаний?

[preset_search.py](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/experiments/preset_search.py) · [README.md](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/preset_search/README.md)

### 3. Модель и выбор измерений

0:55–1:35. Для каждого положения регулятора храним матрицу. Чтобы оценить тройку, перемножаем три матрицы. Крайние размеры равны единице, поэтому на выходе получаем число.

Элементы матриц считаем случайными. Их средние учим воспроизводить измерения, а дисперсии учим отдельно. Для каждой новой точки вычисляем средний прогноз и его разброс. К прогнозу прибавляем стандартное отклонение с весом бета. Так у малоизученного режима появляется шанс. Начинаем с тридцати двух общих точек и потом выбираем по четыре за раунд.

[axis_tt.py](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/pttbo/axis_tt.py) · [synthetic_ucb.py](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/experiments/synthetic_ucb.py)

### 4. Контрольные сравнения

1:35–2:10. В каждой ветви один режим усилен. Мы специально искали задачу, где полезно проверять сильные сочетания. Сумматор выбрали из шести моделей. Для настройки взяли тридцать два примера, включая двенадцать отборочных.

Сначала убираем бонус. Затем возвращаем его и подставляем исходные дисперсии. Важно, что разброс прогноза при этом всё ещё зависит от точки. Сравнение двух строк с одинаковым весом десять показывает вклад обучения. Наконец, перемешиваем оценки между точками.

[screen.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/preset_search/screen.csv) · [tune.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/preset_search/tune.csv) · [combiner_holdout_ru.md](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/docs/combiner_holdout_ru.md)

### 5. Итог поиска

2:10–2:50. Для проверки взяли двести пятьдесят шесть новых реализаций. Середина графика обманчива. После шестидесяти четырёх измерений оба варианта с бонусом почти равны. К концу мы нашли максимум двести раз против ста шестидесяти семи.

Гауссовский процесс нашёл максимум сто шестьдесят два раза. Если переставить оценки разброса между точками, остаётся всего пять успехов. Значит, имеет значение, куда именно модель направляет поиск.

[holdout.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/preset_search/holdout.csv) · [holdout_curves.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/preset_search/holdout_curves.csv) · [holdout_tests.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/preset_search/holdout_tests.csv)

### 6. Два этапа поиска

2:50–3:25. Откуда взялась разница? Уберём случаи, когда оптимальная пара попалась уже на старте. Остаётся двести двадцать примеров. С обучением мы нашли пару в двухстах шести случаях, с начальными дисперсиями в ста сорока одном.

Но даже правильную пару ещё надо согласовать по фазе. Поэтому прибавка в шестьдесят пять пар дала только тридцать пять дополнительных максимумов. На остальных тридцати шести стартах у нас двадцать девять попаданий против тридцати одного. Отсюда общий выигрыш в тридцать три.

[holdout.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/preset_search/holdout.csv) · [holdout_curves.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/preset_search/holdout_curves.csv)

### 7. Без выделенного режима

3:25–4:00. А что, если не задавать по одному сильному режиму? Для ста двадцати восьми новых задач берём все амплитуды из одного распределения. Веса оставляем прежними.

Теперь вариант с обучением нашёл максимум пятьдесят четыре раза, с начальными дисперсиями пятьдесят семь. Значимой разницы нет. Зато посмотрите на среднее отставание от максимума. У нас оно меньше. Если важна точность попадания, подменять её этой метрикой нельзя.

[gain.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/preset_search/gain.csv) · [gain_tests.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/preset_search/gain_tests.csv)

### 8. Вывод

4:00–4:40. Мы отделили вклад обучения дисперсий от эффекта самого бонуса и от выбора его веса. В сумматоре обучение особенно помогло найти выгодную пару. А чтобы проверить роль среднего, взяли три усилителя подряд. У первых двух есть по одной настройке, меняющей знак. Разброс помог найти эту пару, а средний прогноз помог выбрать третью настройку.

Результат зависит от задачи. На пяти программах большой вес бонуса ухудшил поиск быстрой конфигурации. Поэтому на новой задаче я бы сравнивал все три варианта при одном числе испытаний. Спасибо.

[holdout.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/preset_search/holdout.csv) · [gain.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/preset_search/gain.csv) · [replication_summary.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/synthetic_ucb/replication_summary.csv) · [summary.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/ucb_transfer/summary.csv)

## Ответы на вопросы

### 9. Сумматор

При вопросе о физической постановке. В идеальном сумматоре мощности двух выходов в сумме равны сумме входных мощностей. Мы сознательно задали больший штраф за разностный выход. Первая формула получается раскрытием квадратов. Положение третьего регулятора сдвигает относительную фазу. Если сменить режим одного входа, изменится и лучшая фазовая поправка. Алгоритму доступны только номера и измеренная полезность. Это вычислительный опыт без аппаратных измерений.

[combiner_holdout_ru.md](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/docs/combiner_holdout_ru.md) · [preset_search.py](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/experiments/preset_search.py)

### 10. Обучение

Каждый элемент ядра независимо описываем гауссовским распределением. При умножении срезов передаём всю ковариационную матрицу промежуточного вектора. Моменты точны при этом предположении об элементах. Штраф удерживает дисперсии от схлопывания. Мы не восстанавливаем полный байесовский апостериорный закон. Обучение идёт по всем накопленным наблюдениям. При одинаковой истории средние у двух вариантов совпадают.

[axis_tt.py](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/pttbo/axis_tt.py) · [synthetic_ucb.py](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/experiments/synthetic_ucb.py)

### 11. Отбор задачи

Первый опыт нужен для отбора. Первая строка относится к последовательной производственной линии, вторая к тяге двух двигателей, третья к согласованию цепи, две последние к балансировке и поляризации. Мы искали задачу с заметной разницей между обученными и начальными дисперсиями.

[screen.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/preset_search/screen.csv) · [preset_search.py](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/experiments/preset_search.py)

### 12. Вес неопределённости

Все три модели выбирали вес из одного набора. Примеры настройки отделены от проверки. Все три максимума по числу попаданий однозначны.

[tune.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/preset_search/tune.csv) · [combiner_holdout_ru.md](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/docs/combiner_holdout_ru.md)

### 13. Правила выбора

В основной серии вес 6 для ГП выбран по настройке, вес 4 перенесён с каскада. В строке перестановки оценки стандартного отклонения перемешаны между кандидатами. Процессорное время основного поиска по медиане составило 0,78 секунды для TT и 0,61 для ГП.

[holdout.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/preset_search/holdout.csv) · [gain.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/preset_search/gain.csv)

### 14. Парная статистика

Интервалы парного бутстрепа по двадцати тысячам выборок без поправки. В основной серии против начальных дисперсий интервал выигрыша от 5,9 до 19,9 процентного пункта, против ГП от 7,4 до 22,3. В дополнительной серии преимущество по попаданиям перед этими контролями не подтверждено.

[holdout_tests.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/preset_search/holdout_tests.csv) · [gain_tests.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/preset_search/gain_tests.csv)

### 15. Каскад

Это отдельное семейство. При фиксированной третьей настройке две отрицательные амплитуды дают максимум. В отличие от сумматора смена первой настройки пропорционально меняет все 256 значений среза. В первой серии сравнение по попаданиям с ГП с весом четыре после поправки дало p около 0,131.

[summary.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/synthetic_ucb/summary.csv) · [synthetic_ucb.py](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/experiments/synthetic_ucb.py)

### 16. SPTT и другие методы

В работе об SPTT данные поступают извне. Мы добавили правило выбора по среднему и стандартному отклонению. В ансамбле берём разброс прогнозов четырёх TT. На сумматоре эти методы не проверялись.

[summary.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/synthetic_ucb/summary.csv) · [synthetic_ucb.py](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/experiments/synthetic_ucb.py)

### 17. 512 вариантов каскада

Каждый каскад имеет новые коэффициенты и места смены знака. В 25 случаях только TT нашёл точный максимум, в восьми только ГП с весом четыре. После поправки Холма p равно 0,0046. Разность с выбором по одной σ по всем 512 реализациям составляет 96 попаданий. Разница в 79 относится только к сравнению с выбором по разбросу среди 450 стартов без пары.

[replication_summary.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/synthetic_ucb/replication_summary.csv)

### 18. Плавные отклики

В первом опыте на каждом из пяти семейств использовали 24 реализации. Для роторов отбирали 4096 конфигураций из шестнадцати в степени двадцать четыре. Основным показателем был регрет. Отдельный повтор на 128 новых вариантах провели только для согласования фаз.

[summary.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/ordered_search/summary.csv) · [tests.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/ordered_search/tests.csv)

### 19. Периодичность

У регулятора фазы восемь положений. Согласуем четыре сигнала с опорным. На роторах у каждого есть собственный предпочтительный угол и поощряется близость соседей. У ГП на окружности регрет 0,0221 против 0,0213 у Tucker–TT. У обычного ГП было 0,0847.

[phase_summary.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/ordered_search/phase_summary.csv) · [rotors_summary.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/ordered_search/rotors_summary.csv)

### 20. Калибровка

Проверяем 3968 скрытых точек. В таблице медианы по реализациям. Ошибку нормируем на стандартное отклонение скрытых значений. Корреляция ранговая по Спирмену. Эта проверка относится только к задаче согласования фаз. Другие задачи приведены в приложении статьи.

[spread.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/ordered_search/spread.csv) · [ordered_uncertainty.py](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/experiments/ordered_uncertainty.py)

### 21. Перенос на программы

У каждой программы 16 наборов, которые могут пересекаться. VP9 и VP8 кодируют видео, Opus кодирует звук, lrzip сжимает файлы, HSQLDB работает с базой данных. Мы открываем уже измеренные времена из архива. В каждой ячейке сначала показаны попадания, затем среднее нормированное отставание, умноженное на тысячу. Лучшие варианты по программе определены постфактум.

[summary.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/ucb_transfer/summary.csv) · [README.md](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/ucb_transfer/README.md)

### 22. Базисы по осям

У каждой программы 16 наборов, которые могут пересекаться. VP9 и VP8 кодируют видео, Opus кодирует звук, lrzip сжимает файлы, HSQLDB работает с базой данных. Мы открываем уже измеренные времена из архива. В каждой ячейке сначала показаны попадания, затем среднее нормированное отставание, умноженное на тысячу. Лучшие варианты по программе определены постфактум.

[summary.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/ucb_transfer/summary.csv) · [README.md](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/ucb_transfer/README.md)

### 23. Другие представления

У каждой программы 16 наборов, которые могут пересекаться. VP9 и VP8 кодируют видео, Opus кодирует звук, lrzip сжимает файлы, HSQLDB работает с базой данных. Мы открываем уже измеренные времена из архива. В каждой ячейке сначала показаны попадания, затем среднее нормированное отставание, умноженное на тысячу. Лучшие варианты по программе определены постфактум.

[summary.csv](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/ucb_transfer/summary.csv) · [README.md](https://github.com/WeCanStart/ptt-bo/blob/8a292ec7e7e9c802aef032bce82af19adebc4f69/results/ucb_transfer/README.md)
