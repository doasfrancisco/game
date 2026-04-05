"""
Minesweeper game server.

Architecture:
- FastAPI serves the HTML and a WebSocket endpoint
- FastMCP mounted at /mcp exposes game tools for LLM control
- Both human (browser clicks) and LLM (MCP tools) mutate the same game state
- WebSocket pushes state to browser when MCP makes moves
- Human clicks render from the POST response directly
"""

import asyncio
import json
import os
import random

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from fastmcp import FastMCP
from pydantic import BaseModel

load_dotenv()

# ---------------------------------------------------------------------------
# Game state
# ---------------------------------------------------------------------------

ROWS = 10
COLS = 10
MINES = 15

# Cell states: "hidden", "revealed", "flagged"
game = {
    "board": [[0] * COLS for _ in range(ROWS)],
    "visible": [["hidden"] * COLS for _ in range(ROWS)],
    "status": "idle",
    "rows": ROWS,
    "cols": COLS,
    "mines": MINES,
}

# WebSocket subscribers
ws_clients: set[WebSocket] = set()


def init_board(rows: int, cols: int, mines: int, safe_row: int = -1, safe_col: int = -1):
    """Generate a new board. If safe_row/safe_col given, guarantee no mine there."""
    board = [[0] * cols for _ in range(rows)]
    placed = 0
    while placed < mines:
        r, c = random.randint(0, rows - 1), random.randint(0, cols - 1)
        if board[r][c] == -1:
            continue
        if r == safe_row and c == safe_col:
            continue
        board[r][c] = -1
        placed += 1
    # Compute adjacency counts
    for r in range(rows):
        for c in range(cols):
            if board[r][c] == -1:
                continue
            count = 0
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols and board[nr][nc] == -1:
                        count += 1
            board[r][c] = count
    game["board"] = board
    game["visible"] = [["hidden"] * cols for _ in range(rows)]
    game["status"] = "playing"
    game["rows"] = rows
    game["cols"] = cols
    game["mines"] = mines


def flood_reveal(row: int, col: int):
    """Flood-fill reveal from a zero cell."""
    stack = [(row, col)]
    while stack:
        r, c = stack.pop()
        if game["visible"][r][c] == "revealed":
            continue
        game["visible"][r][c] = "revealed"
        if game["board"][r][c] == 0:
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < game["rows"] and 0 <= nc < game["cols"]:
                        if game["visible"][nr][nc] == "hidden":
                            stack.append((nr, nc))


def check_win():
    """Check if all non-mine cells are revealed."""
    for r in range(game["rows"]):
        for c in range(game["cols"]):
            if game["board"][r][c] != -1 and game["visible"][r][c] != "revealed":
                return False
    return True


def do_reveal(row: int, col: int) -> dict:
    """Core reveal logic. Returns result dict."""
    if game["status"] == "idle":
        init_board(game["rows"], game["cols"], game["mines"], safe_row=row, safe_col=col)

    if game["status"] not in ("playing",):
        return get_state_dict() | {"message": f"Game is {game['status']}. Start a new game."}

    if not (0 <= row < game["rows"] and 0 <= col < game["cols"]):
        return get_state_dict() | {"message": "Out of bounds."}

    if game["visible"][row][col] == "revealed":
        return get_state_dict() | {"message": "Already revealed."}

    if game["visible"][row][col] == "flagged":
        return get_state_dict() | {"message": "Cell is flagged. Unflag first."}

    if game["board"][row][col] == -1:
        game["visible"][row][col] = "revealed"
        game["status"] = "lost"
        # Reveal all mines
        for r in range(game["rows"]):
            for c in range(game["cols"]):
                if game["board"][r][c] == -1:
                    game["visible"][r][c] = "revealed"
        return get_state_dict() | {"message": "BOOM! Hit a mine. Game over."}

    flood_reveal(row, col)

    if check_win():
        game["status"] = "won"
        return get_state_dict() | {"message": "You win! All safe cells revealed."}

    return get_state_dict() | {"message": f"Revealed ({row},{col})."}


def do_flag(row: int, col: int) -> dict:
    """Toggle flag on a cell."""
    if game["status"] == "idle":
        return get_state_dict() | {"message": "Start a game by revealing a cell first."}

    if game["status"] not in ("playing",):
        return get_state_dict() | {"message": f"Game is {game['status']}."}

    if not (0 <= row < game["rows"] and 0 <= col < game["cols"]):
        return get_state_dict() | {"message": "Out of bounds."}

    if game["visible"][row][col] == "revealed":
        return get_state_dict() | {"message": "Can't flag a revealed cell."}

    if game["visible"][row][col] == "flagged":
        game["visible"][row][col] = "hidden"
        return get_state_dict() | {"message": f"Unflagged ({row},{col})."}
    else:
        game["visible"][row][col] = "flagged"
        return get_state_dict() | {"message": f"Flagged ({row},{col})."}


def get_state_dict() -> dict:
    """Return game state as the LLM and browser see it."""
    grid = []
    flags = 0
    hidden = 0
    for r in range(game["rows"]):
        row_data = []
        for c in range(game["cols"]):
            vis = game["visible"][r][c]
            if vis == "hidden":
                row_data.append("?")
                hidden += 1
            elif vis == "flagged":
                row_data.append("F")
                flags += 1
            else:
                val = game["board"][r][c]
                row_data.append("*" if val == -1 else str(val))
        grid.append(row_data)

    return {
        "grid": grid,
        "status": game["status"],
        "rows": game["rows"],
        "cols": game["cols"],
        "mines": game["mines"],
        "flags": flags,
        "hidden": hidden,
    }


async def broadcast_state():
    """Push current state to all WebSocket clients."""
    data = json.dumps(get_state_dict())
    dead = set()
    for ws in ws_clients:
        try:
            await ws.send_text(data)
        except Exception:
            dead.add(ws)
    for ws in dead:
        ws_clients.discard(ws)


# ---------------------------------------------------------------------------
# MCP server
# ---------------------------------------------------------------------------

mcp = FastMCP("Minesweeper")


@mcp.tool
async def get_state() -> dict:
    """Get the current game state.

    Returns a grid where:
    - "?" = hidden cell
    - "F" = flagged cell
    - "0"-"8" = revealed cell with adjacent mine count
    - "*" = revealed mine

    Also returns status ("idle", "playing", "won", "lost"), dimensions, mine count, flag count, and hidden cell count.
    """
    return get_state_dict()


@mcp.tool
async def reveal(row: int, col: int) -> dict:
    """Reveal a cell at (row, col). Zero-indexed.

    If the cell is a mine, game over. If the cell has 0 adjacent mines,
    flood-fills to reveal all connected zero cells.

    Returns the updated game state and a message describing what happened.
    """
    result = do_reveal(row, col)
    await broadcast_state()
    return result


@mcp.tool
async def flag(row: int, col: int) -> dict:
    """Toggle a flag on a hidden cell at (row, col). Zero-indexed.

    Flags mark suspected mines. Flagging a flagged cell removes the flag.
    Returns the updated game state.
    """
    result = do_flag(row, col)
    await broadcast_state()
    return result


@mcp.tool
async def new_game(rows: int = 10, cols: int = 10, mines: int = 15) -> dict:
    """Start a new game with the given dimensions and mine count.

    Returns the initial (all hidden) game state.
    """
    game["rows"] = rows
    game["cols"] = cols
    game["mines"] = min(mines, rows * cols - 1)
    game["board"] = []
    game["visible"] = [["hidden"] * cols for _ in range(rows)]
    game["status"] = "idle"
    await broadcast_state()
    return get_state_dict() | {"message": f"New {rows}x{cols} game with {game['mines']} mines. Reveal a cell to start."}


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

mcp_app = mcp.http_app(path="/")
app = FastAPI(title="Minesweeper MCP", lifespan=mcp_app.lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount MCP
app.mount("/mcp", mcp_app)


# WebSocket endpoint — pushes state when MCP makes moves
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    ws_clients.add(websocket)
    try:
        await websocket.send_text(json.dumps(get_state_dict()))
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        ws_clients.discard(websocket)
    except Exception:
        ws_clients.discard(websocket)


# Human move endpoint
class MoveRequest(BaseModel):
    action: str  # "reveal" or "flag"
    row: int
    col: int


@app.post("/move")
async def human_move(req: MoveRequest):
    if req.action == "reveal":
        result = do_reveal(req.row, req.col)
    elif req.action == "flag":
        result = do_flag(req.row, req.col)
    else:
        return {"error": "Unknown action. Use 'reveal' or 'flag'."}
    await broadcast_state()
    return result


# State endpoint (fallback for when SSE initial push is buffered by proxies)
@app.get("/state")
async def get_state_http():
    return get_state_dict()


# Discord OAuth token exchange
class TokenRequest(BaseModel):
    code: str


@app.post("/api/token")
async def discord_token(req: TokenRequest):
    client_id = os.getenv("DISCORD_CLIENT_ID", "")
    client_secret = os.getenv("DISCORD_CLIENT_SECRET", "")
    async with httpx.AsyncClient() as client:
        resp = await client.post(
            "https://discord.com/api/oauth2/token",
            data={
                "client_id": client_id,
                "client_secret": client_secret,
                "grant_type": "authorization_code",
                "code": req.code,
            },
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        data = resp.json()
    return {"access_token": data.get("access_token")}


@app.post("/new")
async def new_game_http():
    game["rows"] = ROWS
    game["cols"] = COLS
    game["mines"] = MINES
    game["board"] = []
    game["visible"] = [["hidden"] * COLS for _ in range(ROWS)]
    game["status"] = "idle"
    await broadcast_state()
    return get_state_dict()


# Serve the HTML
@app.get("/")
async def index():
    with open("index.html", "r") as f:
        return HTMLResponse(f.read())


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=58843)
