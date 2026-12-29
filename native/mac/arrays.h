// Installed before main only in programs that use GPU canvases.
#pragma once
#include <stdbool.h>
#include <stddef.h>

void mac_arrays(void *(*allocate)(size_t, size_t), bool (*release)(void *));
