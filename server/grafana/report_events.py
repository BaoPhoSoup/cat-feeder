"""The three questions about the cats, as numbers for Grafana: is it here, when was it last seen, what is it doing? report_model_runs.py shows them."""
import datetime as dt
import time

from server.events import save_events

DOING = {"away": 0, "moving": 1, "sitting": 2, "lying down": 3}
CAMERA_ON = 10 * 60  # seconds. No sign for this long = we don't know what the cats are doing, so the chart shows nothing


def read_events():
    if not save_events.DB.exists():
        return []
    db = save_events.open_database()
    try:
        last_sign, cats, no_name = save_events.cats_now(db)
        midnight = dt.datetime.combine(dt.date.today(), dt.time()).timestamp()
        # the name of a visit can come after the sit, so look it up
        sits = db.execute("SELECT coalesce(s.cat, (SELECT cat FROM events WHERE visit = s.visit AND event = 'named' AND n > s.n ORDER BY n LIMIT 1), 'no name'), "
                          "count(*) FROM events s WHERE event = 'sat down' AND time > ? GROUP BY 1", [midnight]).fetchall()
        food = db.execute("SELECT cat, count(*) FROM events WHERE event = 'food' AND time > ? GROUP BY 1", [midnight]).fetchall()
    finally:
        db.close()
    now = time.time()
    out = [f"cat_camera_last_sign_seconds_ago {now - last_sign:.0f}"]
    out += [f'cat_last_seen_seconds_ago{{cat="{who}"}} {now - c["seen"]:.0f}' for who, c in cats.items()]
    if now - last_sign < CAMERA_ON:
        out += [f"cat_here_without_name {no_name}"] + [f'cat_doing{{cat="{who}"}} {DOING[c["doing"]]}' for who, c in cats.items()]
    out += [f'cat_sits_today{{cat="{who}"}} {n}' for who, n in sits]
    return out + [f'cat_pretend_food_today{{cat="{who}"}} {n}' for who, n in food]
