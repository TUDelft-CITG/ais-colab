# cython: language_level=3
"""Area of 2D convex hulls, for planar (e.g. locally projected metre) coordinates."""
from libc.math cimport fabs
from libc.stdlib cimport free, malloc, qsort

import numpy as np


cdef struct Point:
    double x
    double y


cdef int compare(const void *a, const void *b) noexcept nogil:
    cdef const Point *p = <const Point *>a
    cdef const Point *q = <const Point *>b
    cdef int order = 0
    if p.x != q.x:
        order = -1 if p.x < q.x else 1
    elif p.y != q.y:
        order = -1 if p.y < q.y else 1
    return order


cdef inline double cross(Point o, Point a, Point b) noexcept nogil:
    cdef double twice_area = (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)
    return twice_area


cdef double hull_area(Point *points, Py_ssize_t n, Point *hull) noexcept nogil:
    """Andrew's monotone chain, then the shoelace formula. Sorts `points` in place.

    `hull` needs room for 2 * n points.
    """
    cdef Py_ssize_t i, k = 0, lower
    cdef double total = 0.0
    if n < 3:
        return 0.0
    qsort(points, n, sizeof(Point), compare)
    for i in range(n):
        while k >= 2 and cross(hull[k - 2], hull[k - 1], points[i]) <= 0:
            k -= 1
        hull[k] = points[i]
        k += 1
    lower = k + 1
    for i in range(n - 2, -1, -1):
        while k >= lower and cross(hull[k - 2], hull[k - 1], points[i]) <= 0:
            k -= 1
        hull[k] = points[i]
        k += 1
    # The last point repeats the first. Areas are taken relative to the first
    # vertex, which keeps precision with large projected coordinates.
    for i in range(1, k - 2):
        total += cross(hull[0], hull[i], hull[i + 1])
    cdef double area = 0.5 * fabs(total)
    return area


def rolling_convex_hull_area(xy, starts):
    """Hull area of xy[starts[i]:i + 1] for every i, for an (n, 2) array xy."""
    xy = np.ascontiguousarray(xy, dtype=np.float64)
    starts = np.ascontiguousarray(starts, dtype=np.intp)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError("expected an (n, 2) array for xy")
    n = xy.shape[0]
    if starts.shape != (n,):
        raise ValueError("starts must be a 1D array of the same length as xy")
    if np.any(starts < 0) or np.any(starts > np.arange(n)):
        raise ValueError("each starts[i] must lie in [0, i]")
    result = np.zeros(n, dtype=np.float64)
    if n == 0:
        return result

    cdef const double[:, ::1] coords = xy
    cdef const Py_ssize_t[::1] first = starts
    cdef double[::1] areas = result
    cdef Py_ssize_t i, j, count, size = n
    cdef Py_ssize_t widest = int(np.max(np.arange(n) - starts)) + 1
    cdef Point *points = <Point *>malloc(widest * sizeof(Point))
    cdef Point *hull = <Point *>malloc(2 * widest * sizeof(Point))
    if points == NULL or hull == NULL:
        free(points)
        free(hull)
        raise MemoryError()

    with nogil:
        for i in range(size):
            count = i - first[i] + 1
            for j in range(count):
                points[j].x = coords[first[i] + j, 0]
                points[j].y = coords[first[i] + j, 1]
            areas[i] = hull_area(points, count, hull)

    free(points)
    free(hull)
    return result


def convex_hull_area(xy):
    """Area of the convex hull of an (n, 2) array of points."""
    n = len(xy)
    if n == 0:
        return 0.0
    starts = np.zeros(n, dtype=np.intp)
    areas = rolling_convex_hull_area(xy, starts)
    area = float(areas[n - 1])
    return area
