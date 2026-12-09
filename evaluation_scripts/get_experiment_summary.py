""" Necessary path addendum if we want to run this script not from the root.
    To run from root call:
    python -m test_scripts.SCRIPTNAME """
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from common_scripts.utils import load_trajectories, load_stats
from common_scripts.RFP_initialization import create_rfp
from model_scripts.hourly_models import HourlyDeterministicLPModel
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from common_scripts.utils import set_plotting_style
set_plotting_style()

# https://ieeexplore.ieee.org/stamp/stamp.jsp?arnumber=10839633&casa_token=-WRwu6R4PLkAAAAA:S8T2feRrOOVXyI0B3crc0-U9FuOidkP-GTvj-mnKkvcuyvo7C3hp5eNw-5UIxHJijxWzoJZz&tag=1

""" For each year we want the following numbers:
    Contracted Revenue, Electricity Revenue, PPA Costs, Electricity Costs, Power consumption, PPA power (contracted power), sold power (da+ba), bought power (da+ba).

    ^ We want to compute the following metrics:
    & Objective-oriented KPIs (computed for each scenario):
    EBITDA = Revenue - costs
    FixedRevenue = Contracted Revenue/(Contracted Revenue + Electricity Revenue)
    Cost Exposure = Electricity Costs/(PPA Costs + Electricity Costs)
    Revenue Exposure = Electricity Revenue/(Contracted Revenue + Electricity Revenue)
    Long exposure = Sold Power/Contracted Power
    Short exposure = Bought Power/Power consumption
    ? Gross exposure = (Sold Power + Bought Power)/Contracted Power

    & Uncertainty KPIs (evaluated across scenarios):
    P90 EBITDA vs expected EBITDA
    Likelihood of contract defaulting
"""

def get_hindsight_solution(trajectory, stats, rfp, model_class=HourlyDeterministicLPModel):
    horizon_days = len(trajectory.reward)
    time_index = pd.to_datetime(pd.date_range(start=trajectory.env_info[0]['time'], end=trajectory.env_info[-1]['time'], freq='h')[:-1], utc=True)
    wind_profile, solar_profile, electricity_price = [], [], []
    solar_cap, wind_cap = stats['solarpower_capacity'], stats['windpower_capacity']
    for t in range(1, horizon_days+1):
        wind_profile += list(trajectory.env_info[t]['ppa_power']['WindPower'] / wind_cap if wind_cap>0 else np.zeros(len(trajectory.env_info[t]['ppa_power']['WindPower'])))
        solar_profile += list(trajectory.env_info[t]['ppa_power']['SolarPower'] / solar_cap if solar_cap>0 else np.zeros(len(trajectory.env_info[t]['ppa_power']['SolarPower'])))
        electricity_price += list(trajectory.env_info[t]['electricity_price'])

    horizon = horizon_days * 24
    allow_spot_buy = stats.get("allow_spot_buy", True)
    inflexible = stats.get("inflexible", False)
    pfm = model_class(rfp,
                        planning_horizon=horizon,
                        decision_horizon=horizon,
                        solver='gurobi',
                        allow_spot_buy=allow_spot_buy,
                        inflexible=inflexible,
                        compute_duals=True,
                        )
    pfm.initialize_model()

    supplier_cf = {}
    for ix, (name, ppa) in enumerate(rfp.get_ppas().items()):
        if ppa.parameters.get("consumes") == 'wind':
            cf = {(name, t): wind_profile[t] for t in range(horizon)}
        elif ppa.parameters.get("consumes") == 'solar':
            cf = {(name, t): solar_profile[t] for t in range(horizon)}
        else:
            cf = {(name, t): 1.0 for t in range(horizon)} # Assumes full availability of non-variable PPAs.
        supplier_cf = {**supplier_cf, **cf}
    
    electricity_price = {t: electricity_price[t] for t in range(horizon)}
    datetime_data = {t: time_index[t] for t in range(horizon)}
    data = {
        None: {
            'T_datetime' : datetime_data,
            'supplier_cf': supplier_cf,
            'electricity_price': electricity_price,
        }
    }
    pfm.build_concrete_instance(data=data)
    pfm.run()
    return pfm

def get_realization_summary(trajectory, stats, rfp, plot_emissions=False):
    horizon_days = len(trajectory.reward)
    T = range(1, horizon_days+1)

    ### * Spot Market Trading Summaries * ###
    # Total revenue:
    el_revenue      = np.sum([trajectory.env_info[t]['el_revenue'] for t in T])
    
    # Detailed streams (Day-Ahead):
    da_prices, da_buy, da_sell = [], [], []
    for t in T:
        da_prices += list(trajectory.env_info[t]['electricity_price'])
        da_buy  += list(trajectory.env_info[t]['dayahead_buy_profile'])
        da_sell += list(trajectory.env_info[t]['dayahead_sell_profile'])
    da_prices, da_buy, da_sell = np.asarray(da_prices), np.asarray(da_buy), np.asarray(da_sell)
    
    el_da_bought = np.sum(da_buy)
    el_da_sold = np.sum(da_sell)
    el_da_revenue = np.sum(da_prices * (da_sell - da_buy))

    if stats.get("balancing_market", False):
        # If our agent is participating in the intraday market then we also evaluate this:
        ba_buy, ba_sell, ba_buy_prices, ba_sell_prices = [], [], [], []
        for t in T:
            ba_buy += list(trajectory.env_info[t]['balancing_buy_profile'])
            ba_sell += list(trajectory.env_info[t]['balancing_sell_profile'])
            ba_buy_prices += list(trajectory.env_info[t]['balancing_buy_prices'])
            ba_sell_prices += list(trajectory.env_info[t]['balancing_sell_prices'])
        ba_buy, ba_sell, ba_buy_prices, ba_sell_prices = np.asarray(ba_buy), np.asarray(ba_sell), np.asarray(ba_buy_prices), np.asarray(ba_sell_prices)

        el_ba_bought = np.sum(ba_buy)
        el_ba_sold = np.sum(ba_sell)
        el_ba_revenue = np.sum(ba_sell * ba_sell_prices) - np.sum(ba_buy * ba_buy_prices)
    else:
        ba_buy  = 0
        ba_sell = 0
        el_ba_revenue   = 0
        el_ba_bought    = 0
        el_ba_sold      = 0
    buy_profile = da_buy + ba_buy
    sell_profile = da_sell + ba_sell
    el_bought = el_ba_bought + el_da_bought
    el_sold = el_ba_sold + el_da_sold

    spot_summary = {"revenue": {"total": el_revenue, "dayahead": el_da_revenue, "balancing": el_ba_revenue},
                    "volumes": {"bought": {"total": el_bought, "dayahead": el_da_bought, "balancing": el_ba_bought},
                                "sold": {"total": el_sold, "dayahead": el_da_sold, "balancing": el_ba_sold}}}

    ### * Capture Price Overview * ###
    capture_price_summary = {}
    capture_price_summary["baseload"] = np.mean(da_prices)
    capture_price_summary["buy"], capture_price_summary["sell"] = {}, {}
    capture_price_summary["buy"]["dayahead"]  = np.sum(da_buy * da_prices) / el_da_bought
    capture_price_summary["sell"]["dayahead"] = np.sum(da_sell * da_prices) / el_da_sold
    if stats.get("balancing_market", False):
        capture_price_summary["buy"]["balancing"]  = np.sum(ba_buy * ba_buy_prices) / el_ba_bought
        capture_price_summary["sell"]["balancing"] = np.sum(ba_sell * ba_sell_prices) / el_ba_sold

    ### * Emissions overview * ###
    grid_emission_factor = []
    for t in T:
        grid_emission_factor += list(trajectory.env_info[t]['electricity_emissions'])
    grid_emission_factor = np.asarray(grid_emission_factor)

    emissions_summary = {}
    emissions_summary["average"] = np.mean(grid_emission_factor)
    emissions_summary["totals"] = {}
    emissions_summary["totals"]["buying"] = np.sum(buy_profile*grid_emission_factor)
    emissions_summary["totals"]["selling"] = np.sum(sell_profile*grid_emission_factor)

    emissions_summary["averages"] = {}
    emissions_summary["averages"]["buying"] = emissions_summary["totals"]["buying"] / el_bought
    emissions_summary["averages"]["selling"] = emissions_summary["totals"]["selling"] / el_sold

    ### * PPA Power Overview * ###
    ppa_profile = {}
    ppas = stats['ppas'].keys()
    for key in ppas:
        l = []
        for t in T:
            l += list(trajectory.env_info[t]['ppa_power'][key])
        ppa_profile[key] = np.asarray(l)
    ppa_production = {key: np.sum(ppa_profile[key]) for key in ppas}
    
    # ppa_prices = {key: stats['ppas'][key].parameters.get('price') for key in ppas} # Change this line if we want to change PPA price assumption. 
    ppa_prices = {key: rfp.get_ppa(key).parameters.get('price') for key in ppas} 
    
    ppa_cost = {key: ppa_production[key] * ppa_prices[key] for key in ppas}
    ppa_capacities = {key: stats['ppas'][key].parameters.get('capacity') for key in ppas}
    ppa_capacity_factor = {key: (np.mean(ppa_profile[key]) / ppa_capacities[key] if ppa_capacities[key] > 0 else 0.0) for key in ppas}
    ppa_capture_prices = {key: (np.sum(ppa_profile[key] * da_prices) / ppa_production[key] if ppa_capacities[key] > 0 else 0.0) for key in ppas}
    capture_price_summary["ppa"] = ppa_capture_prices
    emissions_summary["totals"]["baseload_ppa"] = 0 # emissions_summary["average"] * sum(ppa_production[key] for key in ppas if not(stats['ppas'][key].parameters.get("simulated")))
    emissions_summary["balance"] = emissions_summary["totals"]["buying"] + emissions_summary["totals"]["baseload_ppa"] - emissions_summary["totals"]["selling"]

    power_consumption = np.sum([sum(trajectory.env_info[t]['power_consumption']) for t in T])
    power_contracted = sum(ppa_production.values())

    hydrogen_produced = np.sum([sum(trajectory.env_info[t]['link_productions']['Electrolyzer']) for t in T])

    ammonia_produced = np.sum([sum(trajectory.env_info[t]['link_productions']['Haber Bosch Plant']) for t in T])

    emissions_summary["fuel_emissions_intensity"] = emissions_summary["balance"] / (hydrogen_produced * 120/3.6 + (18.6/3.6 - (120/3.6)/5.5) * ammonia_produced)

    revenue_exposure = el_sold / (el_sold + power_consumption)
    cost_exposure = el_bought / (el_bought + power_contracted)

    short_exposure = el_bought / power_consumption
    long_exposure = el_sold / power_contracted

    balancing_exposure = (el_ba_bought + el_ba_sold) / (el_bought + el_sold)

    ### * Offtaker Contract Overview * ###
    contract_revenues = {cont: np.sum([trajectory.env_info[t]['contract_revenues'][cont] for t in range(1, horizon_days+1)]) for cont in trajectory.env_info[1]['contract_revenues'].keys()}
    contract_penalties = {cont: np.sum([sum(trajectory.env_info[t]['contract_penalties'][cont]) for t in range(1, horizon_days+1)]) for cont in trajectory.env_info[1]['contract_penalties'].keys()}
    contracted_revenue = sum(contract_revenues.values())
    contract_penalty = sum(contract_penalties.values())

    realized_total_revenue = contracted_revenue + spot_summary["revenue"]["total"]

    print("Spot Revenue:", da_prices @ sell_profile, "€")
    print("Spot Costs:", da_prices @ buy_profile, "€")
    print("Bought Power:", buy_profile.sum(), "MWh")
    print("Sold Power:", sell_profile.sum(), "MWh")

    if plot_emissions:
        from data_scripts.data_loader import get_fossil_prices
        hourly_index = pd.to_datetime(pd.date_range(start=pd.Timestamp("20250101 000000"), end=pd.Timestamp("20251231 230000"), freq='h'), utc=True)
        df_fossil = get_fossil_prices(hourly_index)
        hydrogen_production = np.asarray([(trajectory.env_info[t]['link_productions']['Electrolyzer']) for t in T]).reshape(-1) # tH2
        ammonia_production = np.asarray([(trajectory.env_info[t]['link_productions']['Haber Bosch Plant']) for t in T]).reshape(-1) # tNH3
        electricity_consumption = np.asarray([(trajectory.env_info[t]['link_productions']['Grid Connection Point']) for t in T]).reshape(-1) # tNH3
        grid_emissions_rfnbo = grid_emission_factor.copy()
        for t in range(len(grid_emission_factor)):
            if max(df_fossil["ets"].iloc[t]*0.36,20) >= da_prices[t]:
                grid_emissions_rfnbo[t] = 0
        upstream_emissions = buy_profile*grid_emissions_rfnbo #tCO2/MWh * MWh = tCO2
        # abated_emissions = sell_profile*grid_emission_factor #tCO2
        # fuel_production = (hydrogen_production * 120/3.6 + (18.6/3.6 - (120/3.6)/5.5) * ammonia_production) # t * MWh/t = MWh
        nh3_rate = rfp.get_component("Haber Bosch Plant").parameters["rate"]
        hydrogen4ammonia = sum(ammonia_production)/nh3_rate
        hydrogen4hydrogen1 = sum(hydrogen_production) - hydrogen4ammonia
        fuel_production = hydrogen_production * (hydrogen4hydrogen1 * 120 + hydrogen4ammonia * 18.6 * nh3_rate) / sum(hydrogen_production) * 1000 # t*GJ/t * 1000 = MJ
        # fuel_production = hydrogen_production * 120/3.6 
        emissions_intensities = upstream_emissions / fuel_production * 10**6 # tCO2 / MJ * t/g / (MWh / MJ) = gCO2/MJ
        emissions_timeseries = pd.DataFrame(index=hourly_index,data={"Production [MWh]":fuel_production, "Emission Intensity [gCO2/MJ]": emissions_intensities})
        sorted_emissions = emissions_timeseries.sort_values(by="Emission Intensity [gCO2/MJ]")
        sorted_emissions["Cumulative Production [MWh]"] = sorted_emissions["Production [MWh]"].cumsum()

        intensities = emissions_timeseries.groupby(hourly_index.month).mean()["Emission Intensity [gCO2/MJ]"]
        productions = emissions_timeseries.groupby(hourly_index.month).sum()["Production [MWh]"]
        emissions_timeseries_monthly = pd.DataFrame(index=hourly_index.month.unique(),data={"Production [MWh]":productions, "Emission Intensity [gCO2/MJ]": intensities})
        sorted_emissions_monthly = emissions_timeseries_monthly.sort_values(by="Emission Intensity [gCO2/MJ]")
        sorted_emissions_monthly["Cumulative Production [MWh]"] = sorted_emissions_monthly["Production [MWh]"].cumsum()

        fig, ax = plt.subplots(figsize=(9,6))
        plt.plot(sorted_emissions["Cumulative Production [MWh]"],
                sorted_emissions["Emission Intensity [gCO2/MJ]"],
                label="Hourly matched emissions intensity",
                color='green', lw=3)
        plt.plot([0]+list(sorted_emissions_monthly["Cumulative Production [MWh]"]),
                [sorted_emissions_monthly["Emission Intensity [gCO2/MJ]"].iloc[0]]+list(sorted_emissions_monthly["Emission Intensity [gCO2/MJ]"]),
                label="Monthly matched emissions intensity",
                color='blue', lw=3)
        plt.axhline(94*0.3,
                    label="Threshold value for qualifying as RFNBO fuel",
                    color="red",
                    linestyle="--", lw=3)
        plt.axhline(94,
                    label="Fossil fuel comparator",
                    color="black", lw=3)
        plt.xlim(0,max(sorted_emissions["Cumulative Production [MWh]"])*1.005)
        plt.ylim(-0.5,100)
        plt.xlabel("Fuel produced [MWh]")
        plt.ylabel("Emissions Intensity [gCO2/MJ]")
        plt.legend(loc="center left")
        plt.title("Fixed CNS")
        sns.despine()
        plt.tight_layout()
        plt.savefig("documentation/rfnbo_postprocessing/emissions_timing.png")
        plt.close()
        print("RFNBO compliant fuel - Hourly matching: ", round(100*(1-sum(emissions_intensities>94*0.3)/len(emissions_intensities)),2),"%")
        print("RFNBO compliant fuel - Monthly matching: ", round(100*(1-sum(intensities>94*0.3)/len(intensities)),2),"%")

    return (spot_summary, capture_price_summary, emissions_summary, ppa_capacity_factor, contract_revenues, contract_penalties,
            ppa_cost, el_revenue, contracted_revenue, contract_penalty,
            revenue_exposure, cost_exposure, short_exposure, long_exposure, balancing_exposure,
            emissions_summary["fuel_emissions_intensity"], realized_total_revenue, hydrogen_produced, grid_emission_factor, ammonia_produced)

def print_trajectory_summary(trajectory, stats, rfp, model_class = HourlyDeterministicLPModel, opt_model=None, plot_emissions=False):
    normalized = stats.get("normalized",False)
    print("\n----------------------------------\n")
    print("Total reward: ", np.round(sum(trajectory.reward)*1e-6, 2), " M€")

    (spot_summary, capture_price_summary, emissions_summary, ppa_capacity_factor, contract_revenues, contract_penalties,
            ppa_cost, el_revenue, contracted_revenue, contract_penalty,
            revenue_exposure, cost_exposure, short_exposure, long_exposure, balancing_exposure,
            emissions_intensity, realized_total_revenue, hydrogen_produced, grid_emission_factor, ammonia_produced) = get_realization_summary(trajectory=trajectory, stats=stats, rfp=rfp, plot_emissions=plot_emissions)

    #%% Electricity revenue summary
    if opt_model is None:
        opt_model = get_hindsight_solution(trajectory=trajectory, stats=stats, rfp=rfp, model_class=model_class)
    opt_el_revenue = opt_model.decision_results.exp_el_revenue

    opt_da_trade = np.asarray([opt_model.inst.componentBlocks["ElectricitySpot"].out_flow[t].value for t in opt_model.inst.T])
    da_prices = []
    horizon_days = len(trajectory.reward)
    T = range(1, horizon_days+1)
    for t in T:
        da_prices += list(trajectory.env_info[t]['electricity_price'])
    da_prices = np.asarray(da_prices)
    opt_da_buy = (opt_da_trade > 0) * opt_da_trade
    opt_da_sell = -((opt_da_trade < 0) * opt_da_trade)
    print("Opt. Spot Revenue:", da_prices @ opt_da_sell, "€")
    print("Opt. Spot Costs:", da_prices @ opt_da_buy, "€")
    print("Opt. Bought Power:", opt_da_buy.sum(), "MWh")
    print("Opt. Sold Power:", opt_da_sell.sum(), "MWh")

    opt_emissions = emissions_summary["totals"]["baseload_ppa"] + opt_model.decision_results.da_buy @ grid_emission_factor
    opt_hydrogen_produced = opt_model.decision_results.link_production["Electrolyzer"].sum()
    opt_ammonia_produced = opt_model.decision_results.link_production["Haber Bosch Plant"].sum()
    opt_emissions_intensity = opt_emissions / (opt_hydrogen_produced * 120/3.6 + (18.6/3.6 - (120/3.6)/5.5) * opt_ammonia_produced)
    print("Realized scope II emissions intensity:\t", np.round(emissions_intensity,3), "tCO2/MWh")
    print("Optimal scope II emissions intensity:\t", np.round(opt_emissions_intensity,3), "tCO2/MWh")
    print("\n----------------------------------\n")
    print("Achieved electricity revenue:\t", round(spot_summary["revenue"]["total"]))
    print("Optimal electricity revenue:\t", round(opt_el_revenue))

    #%% Fuel sale summary
    opt_contract_revenues = opt_model.planning_results.delivered_revenue
    opt_contract_penalties = {cont : np.sum(opt_model.planning_results.contract_penalty[cont]) for cont in trajectory.env_info[1]['contract_penalties']}
    print("\n----------------------------------\n")
    contract_target = stats['Ammonia1 volume']
    print("Contracted annual ammonia:\t\t", round(contract_target), "t NH3")
    prod_ammonia1 = trajectory.state[-1]['state']['contracts'][1] * (contract_target if normalized else 1)
    print("Annual production intended for contract:", round(prod_ammonia1), "t NH3")
    contract_shortfall = prod_ammonia1 - contract_target
    print("Deviation from required annual amount:\t", round(contract_shortfall), "t NH3")
    print("Achieved contract revenues:\t", contracted_revenue)
    print("Received penalties:\t", contract_penalties)
    print("Optimal contract revenues:\t", opt_contract_revenues)
    print("Optimal contract penalties:\t", opt_contract_penalties)
    print("\n----------------------------------\n")
    
    print("Achieved total revenue:\t", round(realized_total_revenue))
    opt_total_revenue = sum(opt_contract_revenues.values())+opt_el_revenue
    print("Optimal total revenue:\t", round(opt_total_revenue))
    print("Percentage achieved: ", np.round(100 * realized_total_revenue / opt_total_revenue, 2), "%")

    #%% Cost summary
    print("\n----------------------------------\n")
    tot_ppa_costs = sum(ppa_cost.values())
    print("Total PPA costs:\t", round(tot_ppa_costs))
    realized_profits = realized_total_revenue - tot_ppa_costs - sum(contract_penalties.values())
    print("Total realized profits:\t", round(realized_profits))
    optimal_profits = opt_total_revenue - tot_ppa_costs
    print("Total optimal profits:\t", round(optimal_profits))
    profit_percentage = 100 * realized_profits / optimal_profits
    print("Percentage achieved: ", np.round(profit_percentage, 2), "%")

    #%% VRE availability summary
    print("\n----------------------------------\n")
    print("PPA capacity factors: ", ppa_capacity_factor)

    ebitda = realized_profits
    contracted_revenue -= contract_penalty
    contracted_revenue_share = contracted_revenue / (contracted_revenue + spot_summary["revenue"]["total"])
    runtime = trajectory.env_info[-1].get("episode_runtime",0)

    trajectory_summary = {"Optimal Profit [€]": optimal_profits, "Contract Defaulting [€]": contract_penalty,
                        "Profit Percentage [%]": profit_percentage, "EBITDA [€]": ebitda,
                        "Short Exposure [%]": short_exposure, "Long Exposure [%]": long_exposure, 
                        "Revenue Exposure [%]": revenue_exposure, "Cost Exposure [%]": cost_exposure, 
                        "Balancing Exposure [%]": balancing_exposure, "Scope 2 Emissions [tCO2/MWh]": emissions_intensity,
                        "Hydrogen Produced [tH2]": hydrogen_produced, "Episode Runtime [s]": runtime,
                        "Scope 2 Emissions Optimal [tCO2/MWh]": opt_emissions_intensity
                        }
    opt_fuel_produced_gj = opt_ammonia_produced * 18.6 + (opt_hydrogen_produced -
                                                   opt_ammonia_produced/rfp.get_component("Haber Bosch Plant").parameters.get("rate")) * 120 # GJ
    opt_fuel_produced_mwh = opt_fuel_produced_gj / 3.6
    fuel_produced_gj = ammonia_produced * 18.6 + (hydrogen_produced -
                                                   ammonia_produced/rfp.get_component("Haber Bosch Plant").parameters.get("rate")) * 120 # GJ
    fuel_produced_mwh = fuel_produced_gj / 3.6
    capex_annualized = 34683787.67
    opt_costs = tot_ppa_costs - opt_el_revenue + capex_annualized
    realized_costs = tot_ppa_costs - el_revenue + capex_annualized
    lcof_opt_mwh = opt_costs / opt_fuel_produced_mwh
    lcof_opt_gj = opt_costs / opt_fuel_produced_gj
    lcof_real_mwh = realized_costs / fuel_produced_mwh
    lcof_real_gj = realized_costs / fuel_produced_gj
    print("Opt. LCOF:", lcof_opt_mwh,   " €/MWh")
    print("Real LCOF:", lcof_real_mwh,  " €/MWh")
    print("Opt. LCOF:", lcof_opt_gj,    " €/GJ")
    print("Real LCOF:", lcof_real_gj,   " €/GJ")
    return opt_model, trajectory_summary, emissions_summary, capture_price_summary, ppa_capacity_factor


if __name__ == '__main__':
    documentation = False # "Backcasting"
    single_experiment_evaluation = False
    document_optimal_strategy = False

    """ Change the experiment name to the one we want to evaluate: """
    experiment_name = "planningsensitivity_DeterministicHA_production_value_ph_96_spot_True"

    experiments = ("test_DeterministicHA_hourly_target_ph_96_spot_True",
                   "test_DeterministicHA_production_value_ph_96_spot_True",
                   "test_StochasticHA5_production_value_ph_96_spot_True",
                   "test_RecourseAgent1_production_value_ph_96_spot_True",
                   "test_RecourseAgent5_production_value_ph_96_spot_True",
                   "test_RecourseAgent5_DAbidding_production_value_ph_96_spot_True",
                   "test_StrikePriceBiddingAgent1_SP1_production_value_ph_96_spot_True",
                #    "test_StrikePriceBiddingAgent1_SP5_production_value_ph_96_spot_True",
                   "test_BiddingCurveAgent1_D1_ph_96_spot_True",
                   "test_BiddingCurveAgent1_D2_ph_96_spot_True",
                   "test_BiddingCurveAgent1_D3_ph_96_spot_True",
                )
    # experiments = ("planningsensitivity_DeterministicHA_production_value_ph_24_spot_True", 
    #                "planningsensitivity_DeterministicHA_production_value_ph_48_spot_True", 
    #                "planningsensitivity_DeterministicHA_production_value_ph_72_spot_True", 
    #                "planningsensitivity_DeterministicHA_production_value_ph_96_spot_True", 
    #                )
    # experiments = ("test_RecourseAgent5_production_value_ph_96_spot_True",
    #                "test_RecourseAgent5_DAbidding_production_value_ph_96_spot_True",
    #             )
    experiments = ("minload_pwl_ramp_DeterministicHA_hourly_target_ph_96_spot_True_small",
                   "minload_pwl_ramp_DeterministicHA_production_value_ph_96_spot_True_small",
                   "test_RecedingHorizonAgent_ph_96_spot_True_small",
                   "test_AggregateFullHorizonAgent_ph_96_spot_True_small")
    experiments = ("test_contract_DeterministicHA_production_value_ph_96_spot_True_small",)
    experiments = ("backcasting_DeterministicHA_production_value_ph_96_spot_True_small",
                   "backcasting_AggregateFullHorizonAgent_ph_96_spot_True_small",
                   "backcasting_prophet_DeterministicHA_production_value_ph_96_spot_True_small",
                   "backcasting_persistence_DeterministicHA_production_value_ph_96_spot_True_small",)
    experiments = ("test_contract_DeterministicHA_production_value_ph_96_spot_True_small",)
    # experiments = ("test_StrikePriceBiddingAgent1_SP1_production_value_ph_96_spot_True_small",)
    #### We assess the regret of the model:
    # This is the difference in profits between the actions chosen by the agent and the optimal actions
    # chosen by an oracle: A perfect foresight model for the full year.
    # Just load the realized wind, solar, and prices (can be found in trajectory env info)
    # and solve an LP for the full year.
    rfp = create_rfp(layout_file = "rfp_layout - resized.xlsx")

    #%% Trajectory stats:
    if single_experiment_evaluation:
        trajectories = load_trajectories(experiment_name)
        stats = load_stats(experiment_name, csv_version=False)
        print("\n----------------------------------\n")
        print("Experiment: ", experiment_name)
        
        # Initialize DataFrames for each summary
        trajectory_summaries = []
        emissions_summaries = []
        capture_price_summaries = []
        ppa_capacity_factors = []

        for ix in range(len(trajectories)):
            opt_model, trajectory_summary, emissions_summary, capture_price_summary, ppa_capacity_factor = print_trajectory_summary(trajectory=trajectories[ix], stats=stats[ix], rfp=rfp)
            trajectory_summaries.append(trajectory_summary)
            emissions_summaries.append(emissions_summary)
            capture_price_summaries.append(capture_price_summary)
            ppa_capacity_factors.append(ppa_capacity_factor)
            print(f"{experiment_name}'s trajectory number {ix} done")
        os.makedirs(f"evaluation_scripts/processed_results/{experiment_name}", exist_ok=True)
        pd.DataFrame(trajectory_summaries).to_csv(f"evaluation_scripts/processed_results/{experiment_name}/trajectory_summary.csv", index=False)
        pd.DataFrame(emissions_summaries).to_csv(f"evaluation_scripts/processed_results/{experiment_name}/emissions_summary.csv", index=False)
        pd.DataFrame(capture_price_summaries).to_csv(f"evaluation_scripts/processed_results/{experiment_name}/capture_price_summary.csv", index=False)
        pd.DataFrame(ppa_capacity_factors).to_csv(f"evaluation_scripts/processed_results/{experiment_name}/ppa_capacity_factors.csv", index=False)
        print(f"Evaluation of {experiment_name} finished")
    else:
        opt_models = []
        for exp_ix, experiment_name in enumerate(experiments):
            trajectories = load_trajectories(experiment_name)
            stats = load_stats(experiment_name, csv_version=False)

            trajectory_summaries = []
            emissions_summaries = []
            capture_price_summaries = []
            ppa_capacity_factors = []
            
            for ix in range(len(trajectories)):
                if exp_ix == 0:
                    opt_model, trajectory_summary, emissions_summary, capture_price_summary, ppa_capacity_factor = print_trajectory_summary(trajectory=trajectories[ix], stats=stats[ix], rfp=rfp)
                    opt_models.append(opt_model)
                    if documentation:
                        if not os.path.exists(f"documentation/{documentation}"):
                            os.makedirs(f"documentation/{documentation}")
                        prices = [p.value for p in opt_model.inst.electricity_price.values()]
                        imports = list(opt_model.decision_results.link_production["Grid Connection Point"])
                        fig, ax = plt.subplots(figsize=(12,8))
                        plt.scatter(prices, imports, s=2)
                        plt.xlabel("Prices [€/MWh]")
                        plt.ylabel("Net Power Consumption [MW]")
                        plt.savefig(f"documentation/{documentation}/scatter_{exp_ix}.png")
                        plt.close()
                        ss = [[p,i] for p,i in zip(prices, imports)]
                        max_import = max(imports)
                        min_import = min(imports)
                        sort_ss = sorted(ss) # Sort by prices, index 0
                        data = np.asarray(sort_ss)
                        fig, ax = plt.subplots(figsize=(12,8))
                        for jx, datapoint in enumerate(data):
                            plt.bar(jx, datapoint[0] * datapoint[1]/max_import, width=0.1, color="steelblue", edgecolor="steelblue")
                            plt.bar(jx, datapoint[0], width=0.1, color="lightgrey", edgecolor="lightgrey")
                        # plt.bar(0,0, width=0.1, color="steelblue", label="Consuming")
                        # plt.bar(0,0, width=0.1, color="lightgrey", label="Not Consuming")
                        plt.plot(data[:,0], label="100% load", linestyle="-",alpha=0.5, color='black')
                        plt.plot(data[:,0] * 0.9, label="90% load", linestyle="-.",alpha=0.5, color='black')
                        plt.plot(data[:,0] * 0.5, label="50% load", linestyle=":",alpha=0.5, color='black')
                        plt.plot(data[:,0] * min_import/max_import, label="Min. load", linestyle="--",alpha=0.5, color='black')
                        plt.xlabel("Sorted hours")
                        plt.ylabel("Electricity Price [€/MWh]")
                        plt.legend(loc="upper left")
                        plt.savefig(f"documentation/{documentation}/duration_curve_{exp_ix}.png")
                        plt.close()
                else:
                    _, trajectory_summary, emissions_summary, capture_price_summary, ppa_capacity_factor = print_trajectory_summary(trajectory=trajectories[ix], stats=stats[ix], rfp=rfp, opt_model=opt_models[ix])
                
                trajectory_summaries.append(trajectory_summary)
                emissions_summaries.append(emissions_summary)
                capture_price_summaries.append(capture_price_summary)
                ppa_capacity_factors.append(ppa_capacity_factor)
                print(f"{experiment_name}'s trajectory number {ix} done")
            # Make sure the output directory exists
            os.makedirs(f"evaluation_scripts/processed_results/{experiment_name}", exist_ok=True)
            pd.DataFrame(trajectory_summaries).to_csv(f"evaluation_scripts/processed_results/{experiment_name}/trajectory_summary.csv", index=False)
            pd.DataFrame(emissions_summaries).to_csv(f"evaluation_scripts/processed_results/{experiment_name}/emissions_summary.csv", index=False)
            pd.DataFrame(capture_price_summaries).to_csv(f"evaluation_scripts/processed_results/{experiment_name}/capture_price_summary.csv", index=False)
            pd.DataFrame(ppa_capacity_factors).to_csv(f"evaluation_scripts/processed_results/{experiment_name}/ppa_capacity_factors.csv", index=False)
            print(f"Evaluation of {experiment_name} finished")



    
