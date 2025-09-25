import gensim.downloader as api
import argparse


# антонимы существуют только у существительных, прилагательных, глаголов и наречий
part_speech_selection = {
    1: "_VERB",
    2: "_NOUN",
    3: "_ADJ",
    4: "_ADVB"
}


antonym_pairs = [
    ("хороший_ADJ", "плохой_ADJ"),
    ("умный_ADJ", "глупый_ADJ"),
    ("большой_ADJ", "маленький_ADJ"),
    ("сильный_ADJ", "слабый_ADJ"),

    ("день_NOUN", "ночь_NOUN"),
    ("война_NOUN", "мир_NOUN"),
    ("радость_NOUN", "печаль_NOUN"),
    ("богатство_NOUN", "бедность_NOUN"),

    ("любить_VERB", "ненавидеть_VERB"),
    ("приходить_VERB", "уходить_VERB"),
    ("помогать_VERB", "вредить_VERB"),
    ("строить_VERB", "разрушать_VERB")
]


def load_model(modelName):
    """
    Загружает предобученную модель векторных представлений слов с помощью Gensim API.

    :param modelName: Имя модели для загрузки
    :return: Загруженная модель, либо None в случае ошибки.
    """
    try:
        model = api.load(modelName)
        return model
    except Exception as e:
        print(f"Ошибка в скачивание модели: {e}")
        return None


def pars():
    """
    Парсит аргументы командной строки.

    :return: объект с аргументами командной строки.
    """
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "-modelName", type=str, required=False, default="word2vec-ruscorpora-300",
        help="Модель векторизатора"
    )

    parser.add_argument(
        "word", type=str,
        help="Слово для которого будут выведены антонимы"
    )

    parser.add_argument(
        "part_speech", type=int,
        help="Часть речи введенного слова: глагол(1), существительное(2), прилагательное(3), наречие(4)"
    )
    args = parser.parse_args()

    return args


def average_distance_antonyms(model):
    """
    Вычисляет средний вектор смещения между всеми известными парами антонимов.

    :param model: загруженная модель векторных представлений слов.
    :return: среднее смещение между антонимичными словами.
    """
    aver = 0
    for good, bad in antonym_pairs:
        aver += model[bad] - model[good]

    aver /= len(antonym_pairs)

    return aver


def find_antonyms(model, word, topn=5):
    """
    Находит слова, близкие к предполагаемому антониму данного слова, используя модель.

    :param model: загруженная модель слов.
    :param word: слово с частью речи.
    :param topn: количество выводимых слов.
    :return: список кортежей (слово, схожесть) с наиболее подходящими словами.
    """
    try:
        av_antonyms = average_distance_antonyms(model)
        res_ant = model[word] + av_antonyms
        res = model.similar_by_vector(res_ant, topn=topn)
        return res
    except Exception as e:
        print(f"Произошла ошибка при поиске антонимов: {e}")
        return []


def output_antonyms(ant):
    """
    Выводит найденные слова в консоль.

    :param ant: список кортежей (слово, схожесть) с найденными антонимами.
    :return: None
    """
    print("Слова, которыйе могут подойти:")
    for word, _ in ant:
        clean_word = word.rsplit('_', 1)[0]
        print(clean_word, end=" ")
    print()


def main():
    """
     Основная функция программы.

    - Парсит аргументы командной строки.
    - Загружает модель слов.
    - Находит антонимы для заданного слова.
    - Выводит результаты в консоль.
    """
    try:
        args = pars()
    except Exception as e:
        print(f"Ошибка при вводе аргументов: {e}")
        return

    model_instance = load_model(args.modelName)
    if model_instance is not None:
        args.word = args.word.lower()
        args.word += part_speech_selection[args.part_speech]
        antonyms = find_antonyms(model_instance, args.word)
        output_antonyms(antonyms)


main()
