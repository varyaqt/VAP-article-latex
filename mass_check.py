# -*- coding: utf-8 -*-
"""
Массовая проверка: сравнение посчитанного числа мостиков (разрывов белой линии)
с ожидаемым количеством (из имени папки bridges_numbers=n).

Ожидаемая структура:

    data/
      ├── 0/                       # пример #0
      │   ├── origin/              #   эталон (оригинал)
      │   │   └── <изображение>
      │   └── bridges_variants/    #   варианты с дефектами
      │       ├── 1/               #     bridges_number = 1
      │       │   ├── 0/           #       10 примеров...
      │       │   │   └── <изображение>
      │       │   └── ...
      │       ├── 2/
      │       └── ...10/
      ├── 1/
      └── ...49/

Использование:
    python mass_check.py --data data --out report.csv
    # либо python mass_check.py  (по умолчанию data/ в текущей папке)
"""

import argparse
import os
import re
import sys

import cv2
import numpy as np

from scipy import ndimage
from skimage.morphology import skeletonize, remove_small_objects


def load_and_binarize(path, threshold=127):
    """Загружает изображение и возвращает (img, бинарная маска белой линии)."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Файл не найден или не читается: {path}")
    _, binary = cv2.threshold(img, threshold, 255, cv2.THRESH_BINARY)
    return img, binary > 0


def get_skeleton(binary, min_size=10):
    """Скелет белых линий с удалением мелкого мусора."""
    sk = skeletonize(binary)
    return remove_small_objects(sk, min_size=min_size)


def skeleton_graph_ends(skel_mask):
    """Концевые вершины графа скелета (степень == 1). Возвращает (ends, n_verts).

    Число соседей считается свёрткой единичным 3x3-ядром (8-окрестность) —
    арифметически то же самое, что и поцикловый перебор в старой версии,
    но без Python-циклов, т.е. в сотни раз быстрее.
    """
    coords = np.argwhere(skel_mask)
    if len(coords) == 0:
        return [], 0
    nbrs = ndimage.convolve(skel_mask.astype(np.uint8),
                            np.ones((3, 3), np.uint8),
                            mode="constant", cval=0)
    # у пикселя скелета в сумме сам пиксель (+1) плюс соседи;
    # концевая точка = ровно 1 сосед => сумма == 2
    is_end = nbrs[skel_mask] == 2
    ends = [tuple(c) for c in coords[is_end]]
    return ends, len(coords)


def count_defects(ref_binary, test_binary, tol=2.0, min_size=10):
    """
    Считает дефекты в ОБОИХ направлениях:
      * ПЕРЕМЫЧКИ — белое в тесте, которого нет в эталоне (избыток);
      * РАЗРЫВЫ   — белое в эталоне, которого нет в тесте (недостаток).
    Число дефектов = концевые_точки_скелета_маски_разности / 2.
    Возвращает (n_bridges, extra_mask, n_gaps, missing_mask, (ends_extra, ends_missing)).
    """
    dist_to_ref = ndimage.distance_transform_edt(~(ref_binary > 0))
    extra = remove_small_objects((test_binary > 0) & (dist_to_ref > tol), min_size)
    e_ends, _ = skeleton_graph_ends(skeletonize(extra))

    dist_to_test = ndimage.distance_transform_edt(~(test_binary > 0))
    missing = remove_small_objects((ref_binary > 0) & (dist_to_test > tol), min_size)
    m_ends, _ = skeleton_graph_ends(skeletonize(missing))

    # На реальных данных каждая перемычка даёт 4 конца скелета маски разности,
    # поэтому дополнительно делим на 2 (как поправка в ноутбуке: n_gaps // 2).
    n_bridges = len(e_ends) // 2 // 2
    n_gaps = len(m_ends) // 2
    return n_bridges, extra, n_gaps, missing, (len(e_ends), len(m_ends))


def parse_bridges_number(folder_name):
    """Число n из имени папки типа 'bridges_numbers=5' / '1'. Иначе None."""
    m = re.search(r"bridges.?numbers?[=_ ]?(\d+)", folder_name, re.I)
    return int(m.group(1)) if m else None


def find_images_in_dir(folder):
    """Возвращает отсортированный список путей изображений в папке."""
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    out = []
    if not os.path.isdir(folder):
        return out
    for name in sorted(os.listdir(folder)):
        if os.path.splitext(name)[1].lower() in exts:
            out.append(os.path.join(folder, name))
    return out


def find_origin(ex_dir, verbose=False):
    """
    Ищет эталон (origin) внутри папки примера.
    Возможные варианты расположения:
       ex_dir/origin/                — папка 'origin' с любым именем файла;
       ex_dir/origin.png             — файл origin.png прямо в папке примера;
       ex_dir/<любое>/origin.png     — origin.png рекурсивно (в папке origin или иной).
    Возвращает путь к файлу-эталону или None.
    """
    # 1) папка origin/
    origin_dir = os.path.join(ex_dir, "origin")
    files = find_images_in_dir(origin_dir)
    if files:
        return files[0]

    # 2) файл origin.png рядом
    for name in ["origin.png", "origin.jpg", "origin.jpeg", "origin.bmp",
                 "origin.tif", "origin.tiff"]:
        p = os.path.join(ex_dir, name)
        if os.path.isfile(p):
            return p

    # 3) рекурсивный поиск файла с именем origin.* в подпапках примера
    for dirpath, _, fnames in os.walk(ex_dir):
        for fn in fnames:
            if fn.lower().startswith("origin") and \
               os.path.splitext(fn)[1].lower() in {".png", ".jpg", ".jpeg",
                                                    ".bmp", ".tif", ".tiff"}:
                return os.path.join(dirpath, fn)
    return None


def count_breaks_from_reference(ref_bin, test_bin, tol=2.0, min_size=10, mode="sum"):
    """
    Возвращает ЧИСЛО мостиков (дефектов) в тесте относительно эталона,
    используя count_defects() из триангуляция_дефекты.py БЕЗ его изменения.

    mode:
      'sum'   — перемычки + разрывы (итого дефектов);
      'breaks'— только разрывы (недостаток белого);
      'bridges'— только перемычки (избыток белого).
    """
    n_bridges, _extra, n_gaps, _missing, _ = count_defects(
        ref_bin, test_bin, tol=tol, min_size=min_size)
    if mode == "breaks":
        return n_gaps
    if mode == "bridges":
        return n_bridges
    return n_bridges + n_gaps


def find_bridge_groups(ex_dir):
    """
    Рекурсивно ищет папки, имя которых задаёт число мостиков
    (bridges_number=N, bridges_numbers=N, просто '1', '5' и т.п.).
    Для каждой такой папки собирает ВСЕ изображения в ней и во всех
    подпапках любого уровня вложенности.

    Возвращает список (n, [img_path, ...]).
    """
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    groups = []
    for dirpath, dirnames, fnames in os.walk(ex_dir):
        n = parse_bridges_number(os.path.basename(dirpath))
        if n is not None:
            imgs = []
            for dp2, _, fn2 in os.walk(dirpath):
                for fn in sorted(fn2):
                    if os.path.splitext(fn)[1].lower() in exts:
                        imgs.append(os.path.join(dp2, fn))
            if imgs:
                groups.append((n, sorted(imgs)))
    return groups


def process_example(ex, root, tol, min_size, mode):
    """Обрабатывает один пример; возвращает список строк-отчётов."""
    ex_dir = os.path.join(root, ex)
    out = []
    origin_path = find_origin(ex_dir)
    if origin_path is None:
        return [("_skip", f"[skip] {ex}: origin.png не найден")]
    _, ref_bin = load_and_binarize(origin_path)
    ref_skel = get_skeleton(ref_bin)

    groups = find_bridge_groups(ex_dir)
    if not groups:
        return [("_skip", f"[skip] {ex}: нет групп bridges_number=n")]

    for n, img_paths in groups:
        for img_path in img_paths:
            try:
                _, test_bin = load_and_binarize(img_path)
                actual = count_breaks_from_reference(ref_bin, test_bin,
                                                     tol=tol, min_size=min_size,
                                                     mode=mode)
            except Exception as e:
                actual = None
                out.append(("_err", f"  [err] {img_path}: {e}"))
                continue
            out.append(("row", {
                "example": ex,
                "bridges_n": n,
                "expected": n,
                "actual": actual,
                "ok": (actual == n),
                "image": img_path,
            }))
    return out


def run_mass_check(root, tol=2.0, min_size=10, mode="sum", verbose=True, workers=1,
                   on_row=None):
    """
    Обходит структуру и возвращает отчёт в виде:
      {
        'rows': [...],
        'stats': {...},
      }
    workers>1 — распараллеливание по примерам через многопроцессность.
    on_row — необязательный колбэк(row), вызывается для каждой строки по мере
    готовности (для инкрементальной записи CSV).
    """
    examples = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    if verbose:
        print(f"[диагностика] root = {os.path.abspath(root)}")
        print(f"[диагностика] найдено папок примеров: {len(examples)}")

    rows = []
    missing_origin = 0
    no_groups = 0

    def consume(ex, result_list):
        nonlocal missing_origin, no_groups
        ex_rows = []
        for kind, payload in result_list:
            if kind == "_skip":
                missing_origin += 1
                if verbose:
                    print(payload, flush=True)
            elif kind == "_err":
                if verbose:
                    print(payload, flush=True)
            else:
                ex_rows.append(payload)
        for r in ex_rows:
            rows.append(r)
            if on_row is not None:
                on_row(r)
        if verbose:
            print(f"[done] {ex}: {len(ex_rows)} изображений", flush=True)

    if workers > 1:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        pool = ctx.Pool(processes=workers)
        tasks = [(ex, root, tol, min_size, mode) for ex in examples]
        # imap_unordered возвращает пары (задача_из_списка, результат) не по порядку
        for task, result_list in pool.imap_unordered(_mp_wrap, tasks):
            consume(task[0], result_list)
        pool.close()
        pool.join()
    else:
        for ex in examples:
            result_list = process_example(ex, root, tol, min_size, mode)
            consume(ex, result_list)

    # --- статистика ---
    total = len(rows)
    ok = sum(1 for r in rows if r["ok"])
    stats = {
        "examples": len(examples),
        "with_origin": len(set(r["example"] for r in rows)),
        "missing_origin": missing_origin,
        "no_groups": no_groups,
        "total_images": total,
        "correct": ok,
        "accuracy": (ok / total if total else float("nan")),
        "by_n": {},
    }
    for n in sorted(set(r["bridges_n"] for r in rows)):
        sub = [r for r in rows if r["bridges_n"] == n]
        sub_ok = sum(1 for r in sub if r["ok"])
        stats["by_n"][n] = {"total": len(sub), "correct": sub_ok,
                            "accuracy": sub_ok / len(sub)}
    return {"rows": rows, "stats": stats}


def _mp_wrap(task):
    """Обёртка для mp.Pool: принимает кортеж задачи и возвращает (task, результат)."""
    ex, root, tol, min_size, mode = task
    return task, process_example(ex, root, tol, min_size, mode)


def pretty_print(stats):
    print("=" * 60)
    print("Итого:")
    print(f"  примеров (папок 0..49):    {stats['examples']}")
    print(f"  примеров с origin:         {stats['with_origin']}")
    print(f"  примеров без origin:       {stats['missing_origin']}")
    print(f"  без групп bridges_number:  {stats['no_groups']}")
    print(f"  всего изображений:         {stats['total_images']}")
    print(f"  совпало:                   {stats['correct']}")
    print(f"  точность (accuracy):       {stats['accuracy']:.3f}")
    print("-" * 60)
    print("Разбивка по bridges_number=n:")
    for n, d in stats["by_n"].items():
        print(f"  n={n:2d}: {d['correct']:3d}/{d['total']:3d} "
              f"({d['accuracy']:.2f})")
    print("=" * 60)


def main():
    ap = argparse.ArgumentParser(description="Массовая проверка мостиков")
    ap.add_argument("--data", default="data", help="корневая папка с данными")
    ap.add_argument("--out", default="report.csv", help="файл отчёта CSV")
    ap.add_argument("--tol", type=float, default=2.0)
    ap.add_argument("--mode", default="sum",
                    choices=["sum", "breaks", "bridges"],
                    help="какой дефект считать мостиком: sum (все), breaks (только разрывы), "
                         "bridges (только перемычки)")
    ap.add_argument("--workers", type=int, default=1,
                    help="число параллельных процессов (>=2 ускоряет; по умолчанию 1)")
    args = ap.parse_args()

    if not os.path.isdir(args.data):
        sys.exit(f"Папка {args.data} не найдена.")

    import csv
    fieldnames = ["example", "bridges_n", "expected", "actual", "ok", "image"]
    err_fieldnames = ["example", "bridges_n", "expected", "actual", "image"]
    errs_path = os.path.splitext(args.out)[0] + "_errors.csv"

    # CSV-файлы открыты на весь прогон и дописываются по мере поступления строк:
    # при прерывании отчёт будет по уже обработанным примерам.
    with open(args.out, "w", newline="", encoding="utf-8-sig") as f_report, \
         open(errs_path, "w", newline="", encoding="utf-8-sig") as f_errs:
        w = csv.DictWriter(f_report, fieldnames=fieldnames)
        w_err = csv.DictWriter(f_errs, fieldnames=err_fieldnames)
        w.writeheader()
        w_err.writeheader()

        calls = {"n": 0}

        def on_row(r):
            calls["n"] += 1
            if calls["n"] % 100 == 0:
                print(f"[прогресс] обработано изображений: {calls['n']}", flush=True)
            w.writerow(r)
            if not r["ok"]:
                w_err.writerow({k: r[k] for k in err_fieldnames})
            f_report.flush()
            f_errs.flush()

        res = run_mass_check(args.data, tol=args.tol, mode=args.mode,
                             workers=args.workers, verbose=True, on_row=on_row)
        pretty_print(res["stats"])

    print(f"\nCSV-отчёт сохранён: {args.out}")
    print(f"Ошибки сохранены: {errs_path}")


if __name__ == "__main__":
    main()