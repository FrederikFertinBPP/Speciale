""" Necessary path addendum if we want to run this script not from the root. 
    To run from root call:
    python -m test_scripts.SCRIPTNAME """
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
import numpy as np
from data_scripts.data_loader import HistoricalData
from create_scripts.cross_validate_forecaster import train_forecaster, get_data_loader
from time import time


if __name__ == "__main__":
    OUTPUT_DIR = "scenario_data/Historicals/historical_forecasts"
    TRAIN_YEARS = np.asarray([1.])
    train_hours = TRAIN_YEARS * 8760 - 8760
    DAY_AHEAD_HOURS = 24
    FORECAST_HORIZON = 24
    targets = ["price", "solar", "wind"]

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    date_format="%Y-%m-%d %H"
    float_format='%.3f'

    LAST_INSAMPLE_TIME = pd.Timestamp('20151231 230000', tz='UTC')
    forecaster_kwargs = {"other_exog_tags": ["gas_with_ets"], "stochastic_price_model": "GARCH", "weather_years":False}

    #%% Data retrieval - There is only data from 2015 and forward for Portugal
    t_s = time()
    start   = pd.Timestamp('20150101', tz='UTC')
    end     = pd.Timestamp('20251231', tz='UTC')
    data_object = HistoricalData(start=start, end=end, country_code='PT', server='ENTSOE')
    t_e = time()
    print(f"Data retrieval and preprocessing took {t_e-t_s:.2f} seconds.")

    targets = ["price", "solar", "wind"]

    for train_ix, training_horizon in enumerate(train_hours):
        print(f"\n\n{'='*10} TRAINING FORECASTER WITH {TRAIN_YEARS[train_ix]:.2f} YEARS OF TRAINING DATA {'='*10}\n")

        dataloader = get_data_loader(data_object, LAST_INSAMPLE_TIME, training_horizon)
        forecaster = train_forecaster(dataloader, **forecaster_kwargs)

        model = f"SOTA{str(round(float(TRAIN_YEARS[train_ix]),2)).replace(".","_")}year"

        # The online period is walked day-by-day
        df_online = data_object.data.loc[(data_object.data.index.year >= 2016) & (data_object.data.index.year <= 2024)]
        hours_2025 = df_online.index
        online_days = df_online.resample("D").first().index
        n_days = len(online_days)
        print(f"Starting online learning loop over {n_days} days...\n")
        os.makedirs(OUTPUT_DIR + f"/{model}", exist_ok=True)

        for current_day in online_days[(online_days.day_of_year == 1) & (online_days.hour == 0)]:
            len_next_year = ((current_day + pd.DateOffset(years=1)) - current_day).days * 24
            year_sim = data_object.data.loc[current_day-pd.DateOffset(years=1):current_day-pd.Timedelta(hours=1)][["wind","solar", "price"]]
            if len(year_sim) < len_next_year:
                year_sim = pd.concat([year_sim, year_sim.iloc[-(len_next_year-len(year_sim)):]])
            elif len(year_sim) > len_next_year:
                year_sim = year_sim.iloc[-len_next_year:]
            ym = year_sim.index.tz_localize(None).to_period('M')
            solar_caps = ym.map(forecaster.database.caps[forecaster.solar_tag])
            wind_caps  = ym.map(forecaster.database.caps[forecaster.wind_tag])
            year_sim = pd.DataFrame(index=year_sim.index,
                            data={  forecaster.wind_tag: year_sim[forecaster.wind_tag] / wind_caps.values,
                                    forecaster.solar_tag: year_sim[forecaster.solar_tag] / solar_caps.values,
                                    forecaster.price_tag: year_sim[forecaster.price_tag]})
            year_sim = year_sim.set_index(pd.date_range(start=current_day, periods=len_next_year, freq='h'))
            year_sim.to_csv(OUTPUT_DIR + f"/{model}/year_sim_{current_day.strftime('%Y%m%d')}.csv", date_format=date_format, float_format=float_format)

        for day_idx, current_day in enumerate(online_days):
            last_known_ts = dataloader.data.index[-1]
            # ── 1. Forecast next 24 hours ─────────────────────────────────────────
            day_str = current_day.strftime("%Y-%m-%d")
            print("Current time: ", last_known_ts)
            hours_left = sum(df_online.index > last_known_ts)

            start = last_known_ts + pd.Timedelta(hours=1)

            if hours_left >= FORECAST_HORIZON:
                end = last_known_ts + pd.Timedelta(hours=FORECAST_HORIZON)
                hourly_index = pd.to_datetime(pd.date_range(start, end, freq='h'))

                # Own Model:
                fc_24h = forecaster.forecast(start=start,end=end,n_forecasts=1)[0]
                df_forecast = fc_24h.astype(float)

            # ── Save forecasts and simulations, then repeat ───────────────────────
            df_forecast.to_csv(OUTPUT_DIR + f"/{model}/forecast_" + day_str + ".csv", date_format=date_format, float_format=float_format)
            print("  Forecasts and simulations saved for this day.\n")

            # ── 2. Observe actuals for this day ───────────────────────────────────
            dataloader = get_data_loader(data_object, last_known_ts + pd.Timedelta(24,'h'), training_horizon)

            # ── 3. Retrain models on new history ──────────────────────────────────
            forecaster = train_forecaster(dataloader, old_forecaster = forecaster, **forecaster_kwargs)
