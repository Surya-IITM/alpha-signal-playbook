pieces_prev_close = None

def reset():
    global pieces_prev_close
    pieces_prev_close = None

def strategy_Pieces_Of_Eight(bar):
    global pieces_prev_close
    price = bar["close"]
    if pieces_prev_close is None:
        pieces_prev_close = price
        return "FLAT"
    direction = "LONG" if price > pieces_prev_close else "SHORT"
    pieces_prev_close = price
    return direction
