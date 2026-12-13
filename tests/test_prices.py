import datetime as dt
import numpy as np
from v2g.exogenous import day_prices


def test_prices_are_local_time():
    # 2023-06-20 local 05:00-07:00 hourly prices from the CSV's local column: 101.1, 121.6, 143.3 EUR/MWh
    p = day_prices(dt.date(2023, 6, 20), 5, 96)
    assert np.allclose(p[[0, 4, 8]] * 1000, [101.1, 121.6, 143.3], atol=0.05)
    assert np.allclose(p[0:4], p[0])  # one hourly price per four quarters


def test_prices_cover_dst_days():
    for d in [dt.date(2022, 3, 28), dt.date(2022, 10, 31), dt.date(2023, 3, 27), dt.date(2023, 10, 30)]:
        assert np.isfinite(day_prices(d, 5, 96)).all()
