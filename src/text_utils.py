def normalize_with_map(text):
    """Texto en minúsculas con espacios colapsados + mapa a índices del texto original."""
    norm_chars = []
    index_map = []
    prev_space = True
    for i, ch in enumerate(text):
        if ch.isspace():
            if not prev_space:
                norm_chars.append(" ")
                index_map.append(i)
                prev_space = True
        else:
            norm_chars.append(ch.lower())
            index_map.append(i)
            prev_space = False
    return "".join(norm_chars), index_map


def check_extractive_boundary(context, answer, answer_start):
    """Verifica que el span no corte una palabra a la mitad (límite de palabra limpio)."""
    if context[answer_start : answer_start + len(answer)] != answer:
        return False
    end = answer_start + len(answer)
    before_ok = answer_start == 0 or not context[answer_start - 1].isalnum()
    after_ok = end == len(context) or not context[end].isalnum()
    return before_ok and after_ok


def snap_to_word_boundaries(context, start, end):
    """Extiende [start, end) hasta el límite de palabra más cercano en cada lado."""
    while start > 0 and context[start - 1].isalnum():
        start -= 1
    while end < len(context) and context[end].isalnum():
        end += 1
    return start, end


def find_literal_answer(context, answer):
    """Busca `answer` en `context` (case/espacio-insensible) y devuelve (start, texto_literal)
    SIEMPRE con límites de palabra limpios — o (-1, None) si no se encuentra ninguna ocurrencia."""
    start = context.find(answer)
    if start == -1:
        norm_context, idx_map = normalize_with_map(context)
        norm_answer, _ = normalize_with_map(answer)
        if not norm_answer:
            return -1, None
        pos = norm_context.find(norm_answer)
        if pos == -1:
            return -1, None
        start = idx_map[pos]
        end = idx_map[pos + len(norm_answer) - 1] + 1
    else:
        end = start + len(answer)

    start, end = snap_to_word_boundaries(context, start, end)
    return start, context[start:end]
