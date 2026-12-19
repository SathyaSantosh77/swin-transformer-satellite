import torch

from swin_satellite.data import split
from swin_satellite.evaluation import confusion_matrix, per_class_report, top_confusions

CLASSES = ["church", "palace", "ship"]
MATRIX = confusion_matrix([0, 0, 0, 1, 1, 1], [0, 1, 1, 1, 1, 0], 3)


def test_rows_are_true_classes_and_columns_predictions():
    assert MATRIX.tolist() == [[1, 2, 0], [1, 2, 0], [0, 0, 0]]


def test_per_class_numbers_and_a_class_without_images():
    church, palace, ship = per_class_report(MATRIX, CLASSES)
    assert (church["recall"], church["precision"], church["images"]) == (0.3333, 0.5, 3)
    assert palace["f1"] == 0.5714
    assert (ship["recall"], ship["precision"], ship["f1"]) == (0.0, 0.0, 0.0)


def test_confusions_are_sorted_and_leave_out_correct_answers():
    assert top_confusions(MATRIX, CLASSES) == [("church", "palace", 2), ("palace", "church", 1)]


def test_the_split_is_the_same_every_time_and_holds_out_a_fifth():
    data = torch.utils.data.TensorDataset(torch.arange(100))
    (train, test), (_, again) = split(data), split(data)
    assert test.indices == again.indices and len(test) == 20
    assert not set(train.indices) & set(test.indices)
