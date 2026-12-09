# Input data used for analysis

* '/clean_dataframes' contains cvs files with data retrieved from ENTSOE on system level loads, prices, and generation. Emissions in 'backcasting_timeseries.csv' is based on mapping from wind, solar and prices to emissions - fitted on 2024 data for Portugal from ElectricityMaps.
* 'PT_2024_hourly_emissions.csv' is data from ElectricityMaps. Behind paywall for other years.

* '/analysis' contains Excel file analysing the different sources of data for grid generation capacities. Analysing ENTSOE vs Eurostat data.

* 'get_wind_and_solar_capacities_pt.py' retrieves data from REN - Portuguese grid operator. Output file is 'wind_solar_capacity_PT.csv'. Data is on monhtly installed capacities of wind and solar in Portugal from 2025-1 to end of 2025. Appends 2 years with the latest data as projected estimates.

* 'renewablesninja_wind_PT.csv' and 'renewablesninja_pv_PT.csv' is hourly plant generation data for solar (pv) and wind (onshore) in Portugal for 2019. Retrieved from https://www.renewables.ninja/. This data is used to create a mapping from system level ENTSOE data to plant level generation data.

* 'offshore_wind_1979-2017.csv' and 'onshore_wind_1979-2017.csv' and 'pv_optimal.csv' is recreated hourly data for the 1979-2017 time period on a country-level for European countries. 
Source (wind): https://zenodo.org/records/3253876#.XSiVOEdS8l0. Source (PV): https://zenodo.org/records/2613651#.XSiVOkdS8l0. Not directly used currently.

