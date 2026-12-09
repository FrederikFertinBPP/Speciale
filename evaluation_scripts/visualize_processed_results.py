""" Necessary path addendum if we want to run this script not from the root. 
    To run from root call:
    python -m test_scripts.SCRIPTNAME """
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from common_scripts.utils import set_plotting_style
set_plotting_style()

# experiment_name = "test_RecourseAgent1_production_value_ph_96_spot_True"
# experiment_name = "test_RecourseAgent5_production_value_ph_96_spot_True"
# experiment_name = "testDomainsDecisionRuleAgent"
# experiment_name = "test_DeterministicHA_hourly_target_ph_96_spot_True"
# experiment_name = "test_DeterministicHA_production_value_ph_96_spot_True"
# experiment_name = "test_StochasticHA5_production_value_ph_96_spot_True"

""" Base case investigation """
# experiments = ("test_DeterministicHA_hourly_target_ph_96_spot_True",
#                 "test_DeterministicHA_production_value_ph_96_spot_True", 
#                 # "test_StochasticHA5_production_value_ph_96_spot_True",
#                 "test_RecourseAgent1_production_value_ph_96_spot_True",
#                 # "test_RecourseAgent5_production_value_ph_96_spot_True",
#                 "test_StrikePriceBiddingAgent1_SP1_production_value_ph_96_spot_True",
#                 # "test_StrikePriceBiddingAgent1_SP5_production_value_ph_96_spot_True",
#                 "test_BiddingCurveAgent1_D1_ph_96_spot_True",
#                 "test_BiddingCurveAgent1_D2_ph_96_spot_True",
#                 "test_BiddingCurveAgent1_D3_ph_96_spot_True",
#                 "test_RecourseAgent5_DAbidding_production_value_ph_96_spot_True",
#             )
# palette = sns.color_palette("colorblind")
# colors = palette[:len(experiments)]  # Customize as needed
# colors = [palette[0], palette[1], "orange", "pink", "turquoise", "turquoise", "turquoise", palette[2]]
# documentation_dir = "profit_dists"

""" Planning horizon investigation """
# experiments = ("planningsensitivity_DeterministicHA_production_value_ph_24_spot_True", # The last 5 scenarios needs to be run
#                 "planningsensitivity_DeterministicHA_production_value_ph_48_spot_True", # The last 5 scenarios needs to be run
#                 "planningsensitivity_DeterministicHA_production_value_ph_72_spot_True", # Is probably alright.
#                 "planningsensitivity_DeterministicHA_production_value_ph_96_spot_True", # Is probably alright.
#                 )
# colors = 4*['blue']  # Customize as needed
# documentation_dir = "planning_sensitivity"

""" NH3 volume sensitivity """
# scenarios = ["20percent_ammonia", "30percent_ammonia", "40percent_ammonia", "50percent_ammonia", "60percent_ammonia", "70percent_ammonia", "80percent_ammonia"]
# agents = ("DeterministicHA_hourly_target_ph_72_spot_True",
#             "DeterministicHA_production_value_ph_72_spot_True",
#             "RecourseAgent5_DAbidding_production_value_ph_72_spot_True",
#             "DeterministicHA_production_value_ph_72_spot_True_ispmetric_max",
#             "StrikePriceBiddingAgent1_SP1_production_value_ph_72_spot_True_ispmetric_max",
#             )
# experiments = [f"scenario_{scenario}_{agent}" for agent in agents for scenario in scenarios]
# palette = sns.color_palette("colorblind")
# colors = len(scenarios)*[palette[0]] + len(scenarios)*[palette[1]] + len(scenarios)*[palette[2]] + len(scenarios)*[palette[3]] + len(scenarios)*[palette[4]]  # Customize as needed
# documentation_dir = "scenario_comparisons"

""" Bidding strategies """
# experiments = ("test_RecourseAgent1_production_value_ph_96_spot_True",
#                 "test_StrikePriceBiddingAgent1_SP1_production_value_ph_96_spot_True",
#                 "test_BiddingCurveAgent1_D1_ph_96_spot_True",
#                 "test_BiddingCurveAgent1_D2_ph_96_spot_True",
#                 "test_BiddingCurveAgent1_D3_ph_96_spot_True",
#                 "test_RecourseAgent5_DAbidding_production_value_ph_96_spot_True",
#             )
# colors = ['blue'] + ['green'] + 3*['lightgreen'] + ['orange']  # Customize as needed
# documentation_dir = "intraday_bidding_strategies"

# """ PPA only """
# scenarios = ["base_case_no_spot", "no_solar_power", "high_RE_level"]
# agents = ("DeterministicHA_production_value_ph_72_spot_False",
#             "RecourseAgent1_production_value_ph_72_spot_False",
#             "StrikePriceBiddingAgent1_SP1_production_value_ph_72_spot_False",
# )
# experiments = [f"scenario_{scenario}_{agent}" for scenario in scenarios for agent in agents]
# palette = sns.color_palette("colorblind")
# colors = len(scenarios)*palette[:len(agents)]
# documentation_dir = "ppa_only_results"

""" Planning strategy investigations """
documentation_dir = "new_CNS_sensitivity" # "CNS_sensitivity", "CNS_SOTA_sensitivity", "CNS", "CNS_SOTA_sens_2", "CNS_SOTA_sens_3"

if documentation_dir == "new_CNS_sensitivity":
    # experiments = ("minload_pwl_DeterministicHA_production_value_ph_96_spot_True_small",
    #                     "minload_pwl_ramp_DeterministicHA_production_value_ph_96_spot_True_small",
    #                     "planningsensitivity_DeterministicHA_production_value_ph_96_spot_True_small",
    #                     "test_AggregateFullHorizonAgent_ph_96_spot_True_small")

    scenarios = [70, 80, 90, 100, 110, 120]
    agents = ("nSOTA_combined_DeterministicHA_hourly_target_ph_96_spot_True_out_of_sample",
                   "nSOTA_combined_AggregateFullHorizonAgent_ph_96_spot_True_out_of_sample",
                   "nSOTA_combined_DeterministicHA_production_value_ph_96_spot_True_out_of_sample",
                   "nSOTA_combined_RecedingHorizonAgent_ph_96_spot_True_out_of_sample",)
    experiments = [f"{agent}_{str(scenario)}_years" for agent in agents for scenario in scenarios]
    colors = ['dodgerblue'] * len(scenarios) + ['darkolivegreen'] * len(scenarios) + ['darkmagenta'] * len(scenarios) + ['saddlebrown'] * len(scenarios) # Customize as needed
elif documentation_dir == "CNS":
    experiments = ("backcasting_DeterministicHA_hourly_target_ph_96_spot_True_out_of_sample",
                   "backcasting_DeterministicHA_production_value_ph_96_spot_True_out_of_sample",
                   "backcasting_AggregateFullHorizonAgent_ph_96_spot_True_out_of_sample",
                   "backcasting_RecedingHorizonAgent_ph_96_spot_True_out_of_sample",
                   )
    experiments = (exp + "_years" for exp in experiments)
    colors = ['skyblue', 'steelblue', 'lightcoral', 'indigo']  # Customize as needed
elif documentation_dir == "CNS_SOTA_sensitivity":
    scenarios = [70, 80, 90, 100, 110, 120]
    agents = ("SOTA1year_AggregateFullHorizonAgent_ph_96_spot_True_out_of_sample",      
                "backcasting_AggregateFullHorizonAgent_ph_96_spot_True_out_of_sample",
                "SOTA3year_AggregateFullHorizonAgent_ph_96_spot_True_out_of_sample",
                "SOTA1year_DeterministicHA_production_value_ph_96_spot_True_out_of_sample",
                "backcasting_DeterministicHA_production_value_ph_96_spot_True_out_of_sample",
                "SOTA3year_DeterministicHA_production_value_ph_96_spot_True_out_of_sample",
                "SOTA1year_DeterministicHA_hourly_target_ph_96_spot_True_out_of_sample",
                "backcasting_DeterministicHA_hourly_target_ph_96_spot_True_out_of_sample",
                "SOTA3year_DeterministicHA_hourly_target_ph_96_spot_True_out_of_sample",
                )
    agent_names = ["Aggregate\n1yr",
                   "Aggregate\n2yr",
                   "Aggregate\n3yr",
                   "ISP\n1yr",
                   "ISP\n2yr",
                   "ISP\n3yr",
                   "Fixed\n1yr",
                   "Fixed\n2yr",
                   "Fixed\n3yr",
                   ]
    experiments = [f"{agent}_{str(scenario)}_years" for agent in agents for scenario in scenarios]
    colors = ['dodgerblue'] * len(scenarios) + ['blue'] * len(scenarios) + ['darkblue'] * len(scenarios) + \
             ['limegreen'] * len(scenarios) + ['green'] * len(scenarios) + ['darkolivegreen'] * len(scenarios) + \
             ["orchid"] * len(scenarios) + ["mediumorchid"] * len(scenarios) + ["darkorchid"] * len(scenarios) # Customize as needed
if documentation_dir == "CNS_SOTA_sens_2":
    train_periods = np.linspace(1,4,19)
    train_periods = np.concatenate([np.linspace(1,4,19), np.linspace(4.5,10,12)])
    agents = ("AggregateFullHorizonAgent_ph_96_spot_True_out_of_sample",
                "DeterministicHA_production_value_ph_96_spot_True_out_of_sample",)
    agent_names = ["Aggregative", "ISP"]
    forecaster_types = [f"SOTA{str(round(float(train_period),2)).replace(".","_")}year" for train_period in train_periods]
    forecaster_types += ["SOTA_combined"]
    experiments = [f"{forecaster_type}_{agent}_default_years" for agent in agents for forecaster_type in forecaster_types]
    colors = ['darkolivegreen'] * len(forecaster_types) + ['darkmagenta'] * len(forecaster_types) # Customize as needed
if documentation_dir == "CNS_SOTA_sens_3":
    train_periods = np.linspace(1,4,19)
    train_periods = np.concatenate([np.linspace(1,4,19), np.linspace(4.5,10,12)])
    agents = ("AggregateFullHorizonAgent_ph_96_spot_True_out_of_sample",
                "DeterministicHA_production_value_ph_96_spot_True_out_of_sample",)
    agent_names = ["Aggregative", "ISP"]
    forecaster_types = [f"SOTA{str(round(float(train_period),2)).replace(".","_")}year" for train_period in train_periods]
    forecaster_types += ["SOTA_combined"]
    experiments = [f"{forecaster_type}_{agent}_flexible_contract_years" for agent in agents for forecaster_type in forecaster_types]
    colors = ['darkolivegreen'] * len(forecaster_types) + ['darkmagenta'] * len(forecaster_types) # Customize as needed

exp_ebitda = {}
VaR_90_ebitda = {}
short_exposure = {}
long_exposure = {}
cost_exposure = {}
revenue_exposure = {}
balancing_exposure = {}
exp_percentages = {}
VaR_90_percentages = {}

results_dict = {}
cp_dict = {}

plot_individual_experiments = False

for experiment_name in experiments:
    f = experiment_name.split("_")
    if documentation_dir in ["profit_dists", "intraday_bidding_strategies"]:
        name = "".join(f[1:3])
    else:
        name = experiment_name
    scenario_dir = os.path.join("documentation", documentation_dir, experiment_name)
    os.makedirs(scenario_dir, exist_ok=True)
    results = pd.read_csv(f"evaluation_scripts/processed_results/{experiment_name}/trajectory_summary.csv")
    results_dict[name] = results
    # results2 = pd.read_csv(f"evaluation_scripts/processed_results/{experiment_name2}.csv")
    results_cp = pd.read_csv(f"evaluation_scripts/processed_results/{experiment_name}/capture_price_summary.csv")
    cp_dict[name] = results_cp
    exp_percentages[name] = np.mean(results["Profit Percentage [%]"])
    VaR_90_percentages[name] = np.percentile(results["Profit Percentage [%]"],10)
    exp_ebitda[name] = np.mean(results["EBITDA [€]"].values)/1e6
    VaR_90_ebitda[name] = np.percentile(results["EBITDA [€]"].values, 10)/1e6
    short_exposure[name] = np.mean(results["Short Exposure [%]"].values)
    long_exposure[name] = np.mean(results["Long Exposure [%]"].values)
    balancing_exposure[name] = np.mean(results["Balancing Exposure [%]"].values)
    cost_exposure[name] = np.mean(results["Cost Exposure [%]"].values)
    revenue_exposure[name] = np.mean(results["Revenue Exposure [%]"].values)

    if plot_individual_experiments:
        fig, ax = plt.subplots(figsize=(16,12))
        sns.histplot(results["Profit Percentage [%]"], label="Obtained profits", color="red", alpha=0.8, bins=12)
        plt.axvline(np.mean(results["Profit Percentage [%]"]), label="Average obtained profit", lw=5, color='darkred')
        plt.xlabel(f"% of optimal profits")
        plt.ylabel("Occurences")
        plt.legend()
        plt.savefig(os.path.join(scenario_dir, "percentages.png"))
        plt.close()

        fig, ax = plt.subplots(figsize=(16,12))
        sns.histplot(results["EBITDA [€]"].values/1e6, label="EBITDA", color="green", alpha=0.8, bins=12)
        plt.axvline(np.mean(results["EBITDA [€]"].values)/1e6, label="Average EBITDA", lw=5, color='darkgreen')
        plt.axvline(np.percentile(results["EBITDA [€]"].values, 10)/1e6, label="P90 EBITDA", lw=5, color='black')
        plt.xlabel(f"€ (million)")
        plt.ylabel("Occurences")
        plt.legend()
        plt.savefig(os.path.join(scenario_dir, "EBITDA.png"))
        plt.close()

        fig, ax = plt.subplots(figsize=(16,12))
        sns.histplot(results["Optimal Profit [€]"].values/1e6, label="Optimal profits", color="blue", alpha=0.8, bins=12)
        plt.axvline(np.mean(results["Optimal Profit [€]"].values)/1e6, label="Average optimal profit", lw=5, color='darkblue')
        sns.histplot(results["EBITDA [€]"].values/1e6, label="Obtained profits", color="green", alpha=0.8, bins=12)
        plt.axvline(np.mean(results["EBITDA [€]"].values)/1e6, label="Average obtained profit", lw=5, color='darkgreen')
        plt.xlabel(f"€ (million)")
        plt.ylabel("Occurences")
        plt.legend()
        plt.savefig(os.path.join(scenario_dir, "real_and_opt.png"))
        plt.close()

        fig, ax = plt.subplots(figsize=(16,12))
        plt.scatter(results["Optimal Profit [€]"].values/1e6, results["EBITDA [€]"].values/1e6, label="Scenarios", color="green", alpha=0.8, s=50)
        plt.xlabel("Optimal Profits [€ (million)]")
        plt.ylabel("Realized Profits [€ (million)]")
        plt.legend()
        plt.savefig(os.path.join(scenario_dir, "real_and_opt_scatter.png"))
        plt.close()

        fig, ax = plt.subplots(figsize=(16,12))
        sns.histplot(results["Optimal Profit [€]"].values/1e6, label="Optimal profits", color="blue", alpha=0.8, bins=12)
        plt.xlabel("€ (million)")
        plt.ylabel("Occurences")
        plt.legend()
        plt.savefig(os.path.join(scenario_dir, "optimals.png"))
        plt.close()

        fig, ax = plt.subplots(figsize=(16,12))
        sns.histplot(results["Short Exposure [%]"].values, label="Short Exposure", color="green", alpha=0.5, bins=12)
        # sns.histplot(results["Short Exposure"].values, label="Short Exposure (Stoch. Agent)", color="blue", alpha=0.5, bins=12)
        sns.histplot(results["Long Exposure [%]"].values, label="Long Exposure", color="red", alpha=0.5, bins=12)
        # sns.histplot(results["Long Exposure"].values, label="Long Exposure (Stoch. Agent)", color="blue", alpha=0.5, bins=12)
        # if np.max(results["Balancing Exposure [%]"].values) > 0:
        #     sns.histplot(results["Balancing Exposure [%]"].values, label="Balancing Exposure", color="blue", alpha=0.5, bins=12)
        # sns.histplot(results["Balancing Exposure"].values, label="Balancing Exposure (Stoch. Agent)", color="blue", alpha=0.5, bins=12)
        plt.xlabel("Exposure")
        plt.ylabel("Occurences")
        plt.legend()
        plt.savefig(os.path.join(scenario_dir, "exposure.png"))
        plt.close()

        fig, ax = plt.subplots(figsize=(16,12))
        sns.histplot(results["Cost Exposure [%]"].values, label="Cost Exposure", color="green", alpha=0.5, bins=12)
        sns.histplot(results["Revenue Exposure [%]"].values, label="Revenue Exposure", color="red", alpha=0.5, bins=12)

        plt.xlabel("Exposure")
        plt.ylabel("Occurences")
        plt.legend()
        plt.savefig(os.path.join(scenario_dir, "exposure_CR.png"))
        plt.close()

if documentation_dir == "profit_dists":
    labels=["PS I\nBS None", "PS II\nBS None", "PS II\nBS None*", "PS II\nBS I",
            "PS II\nBS II-1D", "PS II\nBS II-2D", "PS II\nBS II-3D", "PS II\nBS III"]
    df = pd.DataFrame()
    for ix, (name, r) in enumerate(results_dict.items()):
        df[labels[ix]] = r["Profit Percentage [%]"]
    fig, ax = plt.subplots(figsize=(12,8))
    box = sns.boxplot(df.values, palette=colors, ax=ax)
    x = np.arange(len(df.columns))
    ax.set_xticks(x)
    ax.set_xticklabels(df.columns, fontweight="bold")
    ax.set_yticks(ax.get_yticks())
    yticklabels = [ytick._text + "%" for ytick in ax.get_yticklabels()]
    ax.set_yticklabels(yticklabels)
    ax.set_ylim(top=100)
    plt.tight_layout()
    plt.savefig(f"documentation/{documentation_dir}/percentage_boxplots.png")
    plt.close()

    for agent in results_dict.keys():
        print(agent)
        print("Percentage:")
        print(round(results_dict[agent]["Profit Percentage [%]"].mean(),1))
        print("EBITDA:")
        print(round(results_dict[agent]["EBITDA [€]"].mean()/1e6,1))
        print("VaR:")
        print(round(results_dict[agent]["EBITDA [€]"].quantile(0.1)/1e6,1))
        print("Emissions:")
        print(round(results_dict[agent]["Scope 2 Emissions [tCO2/MWh]"].mean()/3.6*1000,3))
        print("Defaulting Volume:")
        print(round(results_dict[agent]["Contract Defaulting [€]"].mean()/3600,0))
        print("--------")
    print("Optimal EBITDA:")
    print(round(results["Optimal Profit [€]"].mean()/1e6,1))
    print(round(results["Optimal Profit [€]"].quantile(0.1)/1e6,1))
    print("--------")
    print("Optimal Emissions:")
    print(round(results["Scope 2 Emissions Optimal [tCO2/MWh]"].mean()/3.6*1000,3))

if documentation_dir == "intraday_bidding_strategies":
    labels=["No Bidding", "Internal Strike Price Bidding", "Decision Rule Bidding - 1 domain",
            "Decision Rule Bidding - 2 domains", "Decision Rule Bidding - 3 domains",
            "LP-Integrated Bidding"]
    palette=sns.color_palette("colorblind")
    palette[5] = 'darkgrey'
    figsize = (10,8)

    fig, ax = plt.subplots(figsize=figsize)
    for ix, exp in enumerate(results_dict.keys()):
        sns.kdeplot(results_dict[exp]["Short Exposure [%]"].values*100, label=labels[ix], color=palette[ix], lw=5)
    plt.xlabel("Short Exposure [%]")
    plt.ylabel("Probability Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"documentation/{documentation_dir}/short_exposure_comparison.png")
    plt.close()

    fig, ax = plt.subplots(figsize=figsize)
    for ix, exp in enumerate(results_dict.keys()):
        sns.kdeplot(results_dict[exp]["Long Exposure [%]"].values*100, label=labels[ix], color=palette[ix], lw=5)
    plt.xlabel("Long Exposure [%]")
    plt.ylabel("Probability Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"documentation/{documentation_dir}/long_exposure_comparison.png")
    plt.close()

    fig, ax = plt.subplots(figsize=figsize)
    for ix, exp in enumerate(results_dict.keys()):
        sns.kdeplot(results_dict[exp]["Balancing Exposure [%]"].values*100, label=labels[ix], color=palette[ix], lw=5)
    plt.xlabel("Intra-day Exposure [%]")
    plt.ylabel("Probability Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"documentation/{documentation_dir}/id_exposure_comparison.png")
    plt.close()

    metrics = ["Long Exposure [%]", "Short Exposure [%]", "Balancing Exposure [%]"]
    metric_names = ["Long Exposure [%]", "Short Exposure [%]", "Intra-day Exposure [%]"]
    fig, axs = plt.subplots(1,3, figsize=(18,8))
    for i, metric in enumerate(metrics):
        for ix, exp in enumerate(results_dict.keys()):
            sns.kdeplot(results_dict[exp][metric].values*100, label=labels[ix], color=palette[ix], lw=5, ax=axs[i])
        axs[i].set_xlabel(metric_names[i])
        axs[i].set_ylabel("")
    axs[0].set_ylabel("Probability Density")
    hl, lb = axs[2].get_legend_handles_labels()
    axs[2].set_xlim(0)
    fig.legend(hl, lb, bbox_to_anchor=(0.5, 0.12), loc='upper center', ncol=3)
    fig.tight_layout(rect=[0,0.1,1,1])
    plt.savefig(f"documentation/{documentation_dir}/exposure_comparison.png")
    plt.close()

    for agent in cp_dict.keys(): 
        print(agent)
        print("CP in ID:")
        id_sell = np.mean([float(x.split(": ")[2].split("}")[0]) for x in cp_dict[agent]['sell'].values])
        id_buy = np.mean([float(x.split(": ")[2].split("}")[0]) for x in cp_dict[agent]['buy'].values])
        print("Sell: ", round(id_sell,1))
        print("Buy:", round(id_buy,1))
        print("CP in DA:")
        da_sell = np.mean([float(x.split(": ")[1].split(",")[0]) for x in cp_dict[agent]['sell'].values])
        da_buy = np.mean([float(x.split(": ")[1].split(",")[0]) for x in cp_dict[agent]['buy'].values])
        print("Sell: ", round(da_sell,1))
        print("Buy:", round(da_buy,1))
        print("Overall CP:")
        id_exp = results_dict[agent]["Balancing Exposure [%]"].mean()
        cp_sell = id_sell * id_exp + da_sell * (1-id_exp)
        cp_buy = id_buy * id_exp + da_buy * (1-id_exp)
        print("Sell: ", round(cp_sell,1))
        print("Buy:", round(cp_buy,1))
        print("--------")

fig, ax = plt.subplots(figsize=(16,12))
sns.histplot(results["Optimal Profit [€]"].values/1e6, label="Optimal EBITDA", color="blue", alpha=0.8, bins=12)
plt.axvline(np.mean(results["Optimal Profit [€]"])/1e6, label="Average optimal EBITDA", lw=5, color='darkblue')
plt.xlabel(f"€ (million)")
plt.ylabel("Occurences")
plt.legend()
plt.savefig(f"documentation/{documentation_dir}/optimals.png")
plt.close()

exp_ebitda["Optimal"] = np.mean(results["Optimal Profit [€]"])/1e6
VaR_90_ebitda["Optimal"] = np.percentile(results["Optimal Profit [€]"],10)/1e6


fig, ax = plt.subplots(figsize=(12,8))
x = np.arange(len(exp_ebitda))
width = 0.35
ax.bar(x - width/2, exp_ebitda.values(), width, label="Expected EBITDA")
ax.bar(x + width/2, VaR_90_ebitda.values(), width, label="VaR EBITDA (90%)")
ax.set_xticks(x)
ax.set_xticklabels(exp_ebitda.keys(), rotation=90)
ax.set_yticks(ax.get_yticks())
ax.set_yticklabels(ax.get_yticklabels(),rotation=90)
plt.legend()
plt.ylabel("€ (million)")
plt.tight_layout()
plt.savefig(f"documentation/{documentation_dir}/EBITDA_hist_plot.png")
plt.close()

fig, ax = plt.subplots(figsize=(12,8))
# plt.title("Percentage of traded power in Intrada")
x = np.arange(len(balancing_exposure))
ax.bar(x, np.asarray(list(balancing_exposure.values()))*100, label=r"Intraday Exposure")
ax.set_xticks(x)
ax.set_xticklabels(balancing_exposure.keys(), rotation=90)
ax.set_yticks(ax.get_yticks())
ax.set_yticklabels(ax.get_yticklabels(), rotation=90)
plt.legend()
plt.ylabel("Exposure [%]")
plt.tight_layout()
plt.savefig(f"documentation/{documentation_dir}/balancing_exposure.png")
plt.close()

fig, ax = plt.subplots(figsize=(12,8))
x = np.arange(len(long_exposure))
width = 0.35
ax.bar(x - width/2, np.asarray(list(long_exposure.values()))*100, width, label="Long Exposure")
ax.bar(x + width/2, np.asarray(list(short_exposure.values()))*100, width, label="Short Exposure")
ax.set_xticks(x)
ax.set_xticklabels(long_exposure.keys(), rotation=90)
ax.set_yticks(ax.get_yticks())
ax.set_yticklabels(ax.get_yticklabels(),rotation=90)
plt.legend()
plt.ylabel("Exposure [%]")
plt.tight_layout()
plt.savefig(f"documentation/{documentation_dir}/exposures.png")
plt.close()

df = pd.DataFrame()
for name, r in results_dict.items():
    df[name] = r["EBITDA [€]"] / 1e6
df["Optimal"] = results["Optimal Profit [€]"]/1e6

fig, ax = plt.subplots(figsize=(12,8))
# Create boxplot with patch_artist=True to allow coloring
box = ax.boxplot(df.values, patch_artist=True)
x = np.arange(len(df.columns)) + 1
# Apply colors to each box
for patch, color in zip(box['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.8)
# Style median lines
for median in box['medians']:
    median.set_color('black')
    median.set_linewidth(2)
ax.set_xticks(x)
ax.set_xticklabels(df.columns, rotation=90)
ax.set_yticks(ax.get_yticks())
ax.set_yticklabels(ax.get_yticklabels(), rotation=90)  # Rotate y-axis labels
plt.ylabel("€ (million)")  # Set the y-axis label
plt.tight_layout()  # Adjust layout
plt.savefig(f"documentation/{documentation_dir}/ebitda_boxplot.png")  # Save the figure
plt.close()  # Close the plot


df = pd.DataFrame()
for name, r in results_dict.items():
    df[name] = r["Scope 2 Emissions [tCO2/MWh]"]

fig, ax = plt.subplots(figsize=(12,8))
box = ax.boxplot(df.values, patch_artist=True)
x = np.arange(len(df.columns)) + 1
# Apply colors to each box
for patch, color in zip(box['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.8)
# Style median lines
for median in box['medians']:
    median.set_color('black')
    median.set_linewidth(2)
ax.set_xticks(x)
ax.set_xticklabels(df.columns, rotation=90)
plt.ylabel("tCO2")
yticks=(np.round(np.linspace(ax.get_ylim()[0], ax.get_ylim()[1], 4)/1e4,0)*1e4).astype(int)
plt.yticks(ticks=yticks, labels=yticks, rotation=90)
plt.tight_layout()
plt.savefig(f"documentation/{documentation_dir}/emissions_boxplot.png")
plt.close()

df = pd.DataFrame()
for name, r in results_dict.items():
    df[name] = r["Profit Percentage [%]"]

fig, ax = plt.subplots(figsize=(12,8))
box = sns.boxplot(df.values, palette=colors, ax=ax)
x = np.arange(len(df.columns))
ax.set_xticks(x)
ax.set_xticklabels(df.columns, fontweight="bold", rotation=90)
ax.set_yticks(ax.get_yticks())
yticklabels = [ytick._text + "%" for ytick in ax.get_yticklabels()]
ax.set_yticklabels(yticklabels, rotation=90)
ax.set_ylim(top=100)
plt.tight_layout()
plt.savefig(f"documentation/{documentation_dir}/percentage_boxplots.png")
plt.close()

if documentation_dir == "planning_sensitivity":
    fig, ax = plt.subplots(figsize=(12,8))
    box = sns.boxplot(df.values, palette=colors, ax=ax)
    x = np.arange(len(df.columns))
    ax.set_xticks(x)
    ax.set_xticklabels(["0 h", "24 h", "48 h", "72 h"], fontweight="bold")
    ax.set_yticks(ax.get_yticks())
    yticklabels = [ytick._text + "%" for ytick in ax.get_yticklabels()]
    ax.set_yticklabels(yticklabels)
    ax.set_ylim(top=95)
    plt.tight_layout()
    plt.savefig(f"documentation/{documentation_dir}/percentage_boxplots.png")
    plt.close()
    fig, ax = plt.subplots(figsize=(12,8))
    box = sns.boxplot(df.values, palette=colors, ax=ax)
    x = np.arange(len(df.columns))
    ax.set_xticks(x)
    ax.set_xticklabels(["0 h", "24 h", "48 h", "72 h"], fontweight="bold")
    ax.set_yticks(ax.get_yticks())
    yticklabels = [ytick._text + "%" for ytick in ax.get_yticklabels()]
    ax.set_yticklabels(yticklabels)
    ax.set_ylim(top=100)
    plt.tight_layout()
    plt.savefig(f"documentation/{documentation_dir}/percentage_violins.png")
    plt.close()

if documentation_dir == "scenario_comparisons":
    agent_names = ["PS I\nBS None",
                   "PS II\nBS None",
                   "PS II\nBS III",
                   r"PS $\hat{II}$" +"\nBS None",
                   r"PS $\hat{II}$" +"\nBS I"]
    fig, ax = plt.subplots(figsize=(12,8))
    box = sns.violinplot(df.values, palette=colors, ax=ax)
    x = np.arange(len(df.columns))
    ax.set_xticks(x)
    xticklabels = [str(scenario[:2])+"%" + ("\n"+str(agent) if int(scenario[:2]) == 60 else "") for agent in agent_names for scenario in scenarios] 
    ax.set_xticklabels(xticklabels)
    ax.set_yticks(ax.get_yticks())
    yticklabels = [ytick._text + "%" for ytick in ax.get_yticklabels()]
    ax.set_yticklabels(yticklabels, rotation=90)
    ax.set_ylim(top=100)
    plt.tight_layout()
    plt.savefig(f"documentation/{documentation_dir}/percentage_violinplots.png")
    plt.close()

    df_ebitda = pd.DataFrame()
    df_se = pd.DataFrame()
    df_le = pd.DataFrame()
    df_optimals = pd.DataFrame()
    df_default_magnitude = []
    df_default_rate = []
    # Numpy division where dividing by zero results in 0
    zero_safe_divide = np.vectorize(lambda x, y: x / y if y != 0 else 0)

    for name, r in results_dict.items():
        df_optimals[name] = r["Optimal Profit [€]"]/1e6
        df_ebitda[name] = r["EBITDA [€]"]/1e6
        df_se[name] = r["Short Exposure [%]"]*100
        df_le[name] = r["Long Exposure [%]"]*100
        df_default_magnitude.append(zero_safe_divide(np.sum(r["Contract Defaulting [€]"]/3600), np.sum(r["Contract Defaulting [€]"]>-0.1)))
        df_default_rate.append(100*zero_safe_divide(np.sum(r["Contract Defaulting [€]"]>0), len(r["Contract Defaulting [€]"])))
    dfs = [df_ebitda, df_default_magnitude, df_le, df_se,]
    dfs_names = ["EBITDA [€ million]", r"Defaulted Volume [t NH$_3$]", "Long Exposure [%]", "Short Exposure [%]", ]

    fig, axs = plt.subplots(2, 2, figsize=(15,15))
    x = [int(scenario[:2]) for scenario in scenarios]
    axs = axs.flatten()
    for jx, (dfi, dfi_name) in enumerate(zip(dfs, dfs_names)):
        ax = axs[jx]
        #if dfi_name == r"Defaulting Magnitude [t NH$_3$]":
            #ax2=ax.twinx()
            #ax2.set_ylabel("Defaulting Rate [%]")
            #ax2.set_ylim(-5,100)
        for ix, agent in enumerate(agents):
            slice_ = (len(scenarios)*ix,len(scenarios)*(ix+1))
            if dfi_name == r"Defaulted Volume [t NH$_3$]":
                df_ = pd.Series(dfi).iloc[slice_[0]:slice_[1]]
                # box = ax.scatter(x, df_, color=colors[slice_[0]:slice_[1]], marker="x", s=100, label=agent_names[ix])
                box = ax.plot(x, df_, color=colors[slice_[0]], marker="o", lw=2, markersize=10, label=agent_names[ix])
                #df_ = pd.Series(df_default_rate).iloc[slice_[0]:slice_[1]]
                #box = ax2.plot(x, df_, color=colors[slice_[0]], marker="x", lw=2, markersize=10, label=agent_names[ix])
            else:
                df_ = dfi.iloc[:,slice_[0]:slice_[1]]
                # box = ax.scatter(x, df_.mean(axis=0), color=colors[slice_[0]:slice_[1]], marker="x", s=100, label=agent_names[ix])
                box = ax.plot(x, df_.mean(axis=0), color=colors[slice_[0]], marker="o", markersize=10, label=agent_names[ix])
                if dfi_name == "EBITDA [€ million]":
                    #ax.fill_between(x, df_.quantile(0.2, axis=0), df_.quantile(0.8, axis=0), color=colors[slice_[0]], alpha=0.2)
                    if ix==0:
                        df_ = df_optimals.iloc[:,slice_[0]:slice_[1]]
                        box = ax.plot(x, df_.mean(axis=0), color='black', marker="o", markersize=10, label="Perfect\nForesight")
        ax.set_xticks(x)
        ax.set_xlabel("Contracted Volume [%]")
        ax.set_ylabel(dfi_name)
    hl, lb = axs[0].get_legend_handles_labels()
    fig.legend(hl, lb, ncol=len(agents)+1, bbox_to_anchor=(0.5,0.1), loc="upper center")
    fig.tight_layout(rect=[0,0.1,1,1])
    plt.savefig(f"documentation/{documentation_dir}/scatterplots.png")
    plt.close()

if documentation_dir in ["CNS_sensitivity", "new_CNS_sensitivity"]:
    df = pd.DataFrame()
    for name, r in results_dict.items():
        df[name] = r["Profit Percentage [%]"]
    agent_names = ["Constant",
                   "Aggregative",
                   "ISP",
                   "Receding"]
    fig, ax = plt.subplots(figsize=(12,8))
    box = sns.violinplot(df.values, palette=colors, ax=ax)
    x = np.arange(len(df.columns))
    ax.set_xticks(x)
    xticklabels = [str(scenario)+"kt" + ("\n"+str(agent) if scenario == 90 else "") for agent in agent_names for scenario in scenarios] 
    ax.set_xticklabels(xticklabels)
    ax.set_yticks(ax.get_yticks())
    yticklabels = [ytick._text + "%" for ytick in ax.get_yticklabels()]
    ax.set_yticklabels(yticklabels, rotation=90)
    ax.set_ylim(top=100)
    plt.tight_layout()
    plt.savefig(f"documentation/{documentation_dir}/percentage_violinplots.png")
    plt.close()

    df_ebitda = pd.DataFrame()
    df_se = pd.DataFrame()
    df_le = pd.DataFrame()
    df_optimals = pd.DataFrame()
    df_default_magnitude = []
    df_default_rate = []
    # Numpy division where dividing by zero results in 0
    zero_safe_divide = np.vectorize(lambda x, y: x / y if y != 0 else 0)

    for name, r in results_dict.items():
        df_optimals[name] = r["Optimal Profit [€]"]/1e6
        df_ebitda[name] = r["EBITDA [€]"]/1e6
        df_se[name] = r["Short Exposure [%]"]*100
        df_le[name] = r["Long Exposure [%]"]*100
        df_default_magnitude.append(np.round(zero_safe_divide(np.sum(r["Contract Defaulting [€]"]/3600), np.sum(r["Contract Defaulting [€]"]>-0.1)),2))
        df_default_rate.append(100*zero_safe_divide(np.sum(r["Contract Defaulting [€]"]>0), len(r["Contract Defaulting [€]"])))
    dfs = [df_ebitda, df_default_magnitude, df_le, df_se,]
    dfs_names = ["EBITDA [€ million]", r"Defaulted Volume [t NH$_3$]", "Long Exposure [%]", "Short Exposure [%]", ]

    fig, axs = plt.subplots(2, 2, figsize=(15,15))
    x = [scenario for scenario in scenarios]
    axs = axs.flatten()
    for jx, (dfi, dfi_name) in enumerate(zip(dfs, dfs_names)):
        ax = axs[jx]
        #if dfi_name == r"Defaulting Magnitude [t NH$_3$]":
            #ax2=ax.twinx()
            #ax2.set_ylabel("Defaulting Rate [%]")
            #ax2.set_ylim(-5,100)
        for ix, agent in enumerate(agents):
            slice_ = (len(scenarios)*ix,len(scenarios)*(ix+1))
            if dfi_name == r"Defaulted Volume [t NH$_3$]":
                df_ = pd.Series(dfi).iloc[slice_[0]:slice_[1]]
                # box = ax.scatter(x, df_, color=colors[slice_[0]:slice_[1]], marker="x", s=100, label=agent_names[ix])
                box = ax.plot(x, df_, color=colors[slice_[0]], marker="o", lw=2, markersize=10, label=agent_names[ix])
                #df_ = pd.Series(df_default_rate).iloc[slice_[0]:slice_[1]]
                #box = ax2.plot(x, df_, color=colors[slice_[0]], marker="x", lw=2, markersize=10, label=agent_names[ix])
            else:
                df_ = dfi.iloc[:,slice_[0]:slice_[1]]
                # box = ax.scatter(x, df_.mean(axis=0), color=colors[slice_[0]:slice_[1]], marker="x", s=100, label=agent_names[ix])
                box = ax.plot(x, df_.mean(axis=0), color=colors[slice_[0]], marker="o", markersize=10, label=agent_names[ix])
                if dfi_name == "EBITDA [€ million]":
                    #ax.fill_between(x, df_.quantile(0.2, axis=0), df_.quantile(0.8, axis=0), color=colors[slice_[0]], alpha=0.2)
                    if ix==len(agents)-1:
                        df_ = df_optimals.iloc[:,slice_[0]:slice_[1]]
                        box = ax.plot(x, df_.mean(axis=0), color='black', marker="o", markersize=10, label="Hindsight\nOptimal")
                        ax.set_ylim(bottom=0)
        ax.set_xticks(x)
        ax.set_xlabel(r"Contracted Volume [kt NH$_3$/yr]")
        ax.set_ylabel(dfi_name)
    hl, lb = axs[0].get_legend_handles_labels()
    fig.legend(hl, lb, ncol=len(agents)+1, bbox_to_anchor=(0.5,0.1), loc="upper center")
    fig.tight_layout(rect=[0,0.1,1,1])
    plt.savefig(f"documentation/{documentation_dir}/scatterplots.png")
    plt.close()

    fig, ax = plt.subplots(figsize=(12,8))
    x = np.asarray(x)
    (dfi, dfi_name) = dfs[0], dfs_names[0]
    markers = ["s", "o", "*", "v", ]
    markersizes = [10,10,10,10 ]
    for ix, agent in enumerate(agents):
        slice_ = (len(scenarios)*ix,len(scenarios)*(ix+1))
        df_ = dfi.iloc[:,slice_[0]:slice_[1]]
        box = ax.plot(x, df_.mean(axis=0), color=colors[slice_[0]], marker=markers[ix], markersize=markersizes[ix], label=agent_names[ix])
        if dfi_name == "EBITDA [€ million]":
            if ix==len(agents)-1:
                df_ = df_optimals.iloc[:,slice_[0]:slice_[1]]
                box = ax.plot(x, df_.mean(axis=0), color='black', marker="$H$", markersize=10, label="Hindsight", linestyle="--")
    ax.axvline(100,linestyle="--",alpha=0.3, color="black")
    ax.annotate("Base\ncontract",xy=(100,22),va="center",ha="center")
    ax.set_xlim(x[0]-2,x[-1]+2)
    ax.set_xticks(x)
    ax.set_xlabel(r"Contracted volume [kt NH$_3$/yr]")
    ax.set_ylabel(dfi_name)
    ax.legend(ncol=1, loc="best", fontsize=18)
    ax.grid(axis='y')
    x_lims = ax.get_xlim()

    # --- secondary x-axis, moved to the bottom ---
    ax2 = ax.twiny()
    ax2.grid(False)
    conv = lambda x: ((x*1000) / (15.9242*8760) * 100).astype(int)
    ticks = conv(x)
    ax2.set_xticks(ticks)

    # move ticks, tick labels, and axis label from top to bottom
    ax2.xaxis.set_ticks_position("bottom")
    ax2.xaxis.set_label_position("bottom")
    ax2.tick_params(axis='x', labelcolor='black')

    # push the whole spine further down so it doesn't collide with the first axis
    ax2.spines["bottom"].set_position(("outward", 60))
    ax2.spines["top"].set_visible(False)   # hide the now-unused top spine
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_visible(False)

    ax2.set_xlim(left=conv(x_lims[0]), right=conv(x_lims[1]))
    ax2.set_xlabel(r"NH$_3$ synthesis - average CF [%]")

    ax.set_ylim(bottom=20, top=50)
    sns.despine(ax=ax)
    plt.tight_layout()
    plt.savefig(f"documentation/{documentation_dir}/scatterplot.pdf", dpi=600)
    plt.close()

    prices = [800,900,1000,1100]
    fig, axs = plt.subplots(2,2,figsize=(16,12),sharex=True,sharey=True)
    axs[1,0].set_xlabel(r"Contracted volume [kt NH$_3$/yr]")
    axs[1,1].set_xlabel(r"Contracted volume [kt NH$_3$/yr]")
    axs[0,0].set_ylabel("EBITDA [M€]")
    axs[1,0].set_ylabel("EBITDA [M€]")
    axs = axs.flatten()
    for ax_ix,price in enumerate(prices):
        ax=axs[ax_ix]
        x = np.asarray(x)
        (dfi, dfi_name) = dfs[0], dfs_names[0]
        
        for ix, agent in enumerate(agents):
            slice_ = (len(scenarios)*ix,len(scenarios)*(ix+1))
            df_ = dfi.iloc[:,slice_[0]:slice_[1]]
            box = ax.plot(x, df_.mean(axis=0) + np.asarray(scenarios) * 1000 * (price-1100) /10**6, color=colors[slice_[0]], marker=markers[ix], markersize=10, label=agent_names[ix])
            if dfi_name == "EBITDA [€ million]":
                if ix==len(agents)-1:
                    df_ = df_optimals.iloc[:,slice_[0]:slice_[1]]
                    box = ax.plot(x, df_.mean(axis=0) + np.asarray(scenarios) * 1000 * (price-1100) /10**6, color='black', marker="$H$", markersize=10, label="Hindsight",linestyle="--")
        ax.set_xlim(x[0]-1,x[-1]+1)
        ax.set_xticks(x)
        x_lims = ax.get_xlim()
        ax.grid(axis="y")
        ax.set_ylim(bottom=-5, top=50)
        ax.set_title(r"NH$_3$ price: " + str(price) + " €/t")
    hl,lb = ax.get_legend_handles_labels()
    fig.legend(handles=hl,labels=lb,ncol=5, bbox_to_anchor=(0.5,0.06), loc="upper center")
    sns.despine()
    fig.tight_layout(rect=[0,0.05,1,1])
    plt.savefig(f"documentation/{documentation_dir}/ammoniaprice_scatterplots.pdf", dpi=600)
    plt.close()

if documentation_dir == "CNS_SOTA_sensitivity":
    df = pd.DataFrame()
    for name, r in results_dict.items():
        df[name] = r["Profit Percentage [%]"]
    df_ebitda = pd.DataFrame()
    df_se = pd.DataFrame()
    df_le = pd.DataFrame()
    df_optimals = pd.DataFrame()
    df_default_magnitude = []
    df_default_rate = []
    # Numpy division where dividing by zero results in 0
    zero_safe_divide = np.vectorize(lambda x, y: x / y if y != 0 else 0)
    for name, r in results_dict.items():
        df_optimals[name] = r["Optimal Profit [€]"]/1e6
        df_ebitda[name] = r["EBITDA [€]"]/1e6
        df_se[name] = r["Short Exposure [%]"]*100
        df_le[name] = r["Long Exposure [%]"]*100
        df_default_magnitude.append(np.round(zero_safe_divide(np.sum(r["Contract Defaulting [€]"]/3600), np.sum(r["Contract Defaulting [€]"]>-0.1)),2))
        df_default_rate.append(100*zero_safe_divide(np.sum(r["Contract Defaulting [€]"]>0), len(r["Contract Defaulting [€]"])))
    dfi = df_ebitda
    dfi_name = "EBITDA [€ million]"

    ebitdas = np.asarray(dfi.values).reshape(len(agents), len(forecaster_types))
    fig, ax = plt.subplots(figsize=(12,8))
    # sns.boxplot(data=ebitdas.T, palette=["red", "blue"], ax=ax)

    x = np.asarray([scenario for scenario in scenarios])
    for ix, agent in enumerate(agents):
        slice_ = (len(scenarios)*ix,len(scenarios)*(ix+1))
        df_ = dfi.iloc[:,slice_[0]:slice_[1]]
        # box = ax.scatter(x, df_.mean(axis=0), color=colors[slice_[0]:slice_[1]], marker="x", s=100, label=agent_names[ix])
        box = ax.plot(x, df_.mean(axis=0), color=colors[slice_[0]], marker="o", markersize=10, label=agent_names[ix])
        if ix==len(agents)-1:
            df_ = df_optimals.iloc[:,slice_[0]:slice_[1]]
            box = ax.plot(x, df_.mean(axis=0), color='black', marker="o", markersize=10, label="Hindsight\nOptimal")
    ax.set_xlim(x[0]-5,x[-1]+5)
    ax.set_xticks(x)
    ax.set_xlabel(r"Contracted Volume [kt NH$_3$/yr]")
    ax.set_ylabel(dfi_name)
    ax.legend(ncol=len(agents)+1, loc="best", fontsize=14)
    x_lims = ax.get_xlim()
    ax2 = ax.twiny()
    ax2.grid(False)
    conv = lambda x: ((x*1000) / (15.9242*8760) * 100).astype(int)
    ticks = conv(x)
    ax2.set_xticks(ticks)
    ax2.tick_params(axis='x', labelcolor='black')
    ax2.set_xlim(left=conv(x_lims[0]), right=conv(x_lims[1]))
    ax2.spines["top"].set_position(("outward", 0))
    ax2.set_xlabel(r"Fuel synthesis - CF (%)")
    # ax.set_ylim(bottom=0)
    # fig.tight_layout(rect=[0,0.1,1,1])
    ax.set_ylim(bottom=15)
    plt.tight_layout()
    plt.savefig(f"documentation/{documentation_dir}/scatterplot.png")
    plt.close()

if documentation_dir == "CNS_SOTA_sens_2" or documentation_dir == "CNS_SOTA_sens_3":
    df_ebitda = pd.DataFrame()
    for name, r in results_dict.items():
        df_ebitda[name] = r["EBITDA [€]"]/1e6
    dfi = df_ebitda
    dfi_name = "EBITDA [€ million]"
    
    ebitdas = np.asarray(dfi.values).reshape(len(agents), len(forecaster_types))
    pd.DataFrame(data=ebitdas.T, columns=agent_names).to_csv(f"documentation/{documentation_dir}/ebitdas.csv")
    fig, ax = plt.subplots(figsize=(12,8))
    sns.boxplot(data=ebitdas.T, palette=["darkolivegreen", "darkmagenta"],
                fill=False, ax=ax, linewidth=3, zorder=0,
                boxprops={"alpha":0.5}, flierprops={"alpha":0.5}, whiskerprops={"alpha":0.5},
                medianprops={"alpha":0.5}, capprops={"alpha":0.5}, capwidths=0.3)
    sns.scatterplot(x=[0]*len(forecaster_types),y=ebitdas[0,:], color="darkolivegreen", ax=ax)
    sns.scatterplot(x=[1]*len(forecaster_types),y=ebitdas[1,:], color="darkmagenta", ax=ax)
    sns.scatterplot(x=[0,1],y=np.mean(ebitdas,axis=1), color=["darkolivegreen","darkmagenta"], ax=ax, marker="x", s=300)
    ax.set_ylabel("M€")
    ax.set_xticks([0,1])
    ax.set_xticklabels(agent_names,fontweight="bold")
    ax.set_ylim(32,42)
    sns.despine()
    plt.tight_layout()
    plt.savefig(f"documentation/{documentation_dir}/ebitda_boxplot_comparison.png")
    plt.close()

    df = pd.read_excel("setup_files/results/article_updated/earnings boxplot.xlsx")
    CVaR = df.values[1:11,1]
    neutral = df.values[13:,1]
    ebitdas2 = np.asarray([neutral, CVaR])
    ebitdas2 = ebitdas2.astype(float)
    fig, ax = plt.subplots(figsize=(12,8))
    sns.boxplot(data=ebitdas2.T/10**6, palette=["green", "blue"],
                fill=False, ax=ax, linewidth=3, zorder=0,
                boxprops={"alpha":0.5}, flierprops={"alpha":0.5}, whiskerprops={"alpha":0.5},
                medianprops={"alpha":0.5}, capprops={"alpha":0.5}, capwidths=0.3)
    sns.scatterplot(x=[0]*len(CVaR),y=ebitdas2[0,:]/10**6, color="darkgreen", ax=ax)
    sns.scatterplot(x=[1]*len(CVaR),y=ebitdas2[1,:]/10**6, color="darkblue", ax=ax)
    sns.scatterplot(x=[0,1],y=np.mean(ebitdas2,axis=1)/10**6, color=["darkgreen","darkblue"],
                    ax=ax, marker="x", s=300)
    ax.set_ylabel("M€")
    ax.set_xticks([0,1])
    ax.set_xticklabels(["Risk-Neutral", "CVaR-Aware"], fontweight="bold")
    ax.set_ylim(0,160)
    sns.despine()
    plt.tight_layout()
    plt.savefig(f"documentation/{documentation_dir}/ebitdas_insample.png")
    plt.close()

    flag = "SOTA_combined" in forecaster_types
    fig,ax = plt.subplots(figsize=(12,8))

    plt.scatter(train_periods, (ebitdas[0,:-1] if flag else ebitdas[0,:]),label="Aggregative")
    plt.scatter(train_periods, (ebitdas[1,:-1] if flag else ebitdas[1,:]),label="ISP")
    plt.legend()
    plt.xlabel("Training Period (years)")
    plt.ylabel("M€")
    plt.tight_layout()
    plt.savefig(f"documentation/{documentation_dir}/ebitdas_dependent_on_train_period.png")
    plt.close()



df = pd.DataFrame()
for name, r in results_dict.items():
    df[name + "_emissions"] = r["Scope 2 Emissions [tCO2/MWh]"] / 3.6 * 1000
    df[name + "_shortexposure"] = r["Short Exposure [%]"]
    df[name + "_longexposure"] = r["Long Exposure [%]"]
    df[name + "_ebitda"] = r["EBITDA [€]"] / 1e6

if documentation_dir == "profit_dists":
    fig, ax = plt.subplots(figsize=(12,8))
    ax.scatter(df["RecourseAgent5DAbidding_ebitda"], df["RecourseAgent5DAbidding_emissions"], color='blue', alpha=0.7, s=30)
    plt.ylabel("tCO2 Emissions")
    plt.xlabel("EBITDA (€ million)")
    plt.title("Emissions vs EBITDA for DA Bidding Recourse Agent")
    plt.savefig(f"documentation/{documentation_dir}/emissions_vs_ebitda_DAbiddingagent.png")
    plt.show()

    # Short Exposure for various agents vs EBITDA
    fig, ax = plt.subplots(figsize=(12,8))

    x, y = df["DeterministicHAproduction_ebitda"], df["DeterministicHAproduction_shortexposure"]
    ax.scatter(x,y, color='blue', alpha=0.7, s=10, label="Deterministic HA")
    ax.scatter(np.mean(x), np.mean(y), color='blue', marker='x', s=200, lw=3)
    # x, y = df["StochasticHA5production_ebitda"], df["StochasticHA5production_shortexposure"]
    # ax.scatter(x, y, color='green', alpha=0.7, s=10, label="Stochastic HA5")
    # ax.scatter(np.mean(x), np.mean(y), color='green', marker='x', s=200, lw=3)
    x, y = df["RecourseAgent1production_ebitda"], df["RecourseAgent1production_shortexposure"]
    ax.scatter(x, y, color='red', alpha=0.7, s=10, label="Recourse Agent")
    ax.scatter(np.mean(x), np.mean(y), color='red', marker='x', s=200, lw=3)
    x, y = df["RecourseAgent5DAbidding_ebitda"], df["RecourseAgent5DAbidding_shortexposure"]
    ax.scatter(x, y, color='orange', alpha=0.7, s=10, label="Recourse Agent DA bidding")
    ax.scatter(np.mean(x), np.mean(y), color='orange', marker='x', s=200, lw=3)
    # x, y = df["RecourseAgent5production_ebitda"], df["RecourseAgent5production_shortexposure"]
    # ax.scatter(x, y, color='brown', alpha=0.7, s=10, label="Recourse Agent Stoch.")
    # ax.scatter(np.mean(x), np.mean(y), color='brown', marker='x', s=200, lw=3)

    plt.xlabel("EBITDA (€ million)")
    plt.ylabel("Short Exposure [%]")
    plt.title("EBITDA vs Exposure")
    plt.legend()
    plt.savefig(f"documentation/{documentation_dir}/ebitda_vs_shortexp.png")
    plt.close()


    # Long Exposure for various agents vs EBITDA
    fig, ax = plt.subplots(figsize=(12,8))

    x, y = df["DeterministicHAproduction_ebitda"], df["DeterministicHAproduction_longexposure"]
    ax.scatter(x,y, color='blue', alpha=0.7, s=10, label="Deterministic HA")
    ax.scatter(np.mean(x), np.mean(y), color='blue', marker='x', s=200, lw=3)
    # x, y = df["StochasticHA5production_ebitda"], df["StochasticHA5production_longexposure"]
    # ax.scatter(x, y, color='green', alpha=0.7, s=10, label="Stochastic HA5")
    # ax.scatter(np.mean(x), np.mean(y), color='green', marker='x', s=200, lw=3)
    x, y = df["RecourseAgent1production_ebitda"], df["RecourseAgent1production_longexposure"]
    ax.scatter(x, y, color='red', alpha=0.7, s=10, label="Recourse Agent")
    ax.scatter(np.mean(x), np.mean(y), color='red', marker='x', s=200, lw=3)
    # x, y = df["RecourseAgent5DAbidding_ebitda"], df["RecourseAgent5DAbidding_longexposure"]
    # ax.scatter(x, y, color='orange', alpha=0.7, s=10, label="Recourse Agent DA bidding")
    # ax.scatter(np.mean(x), np.mean(y), color='orange', marker='x', s=200, lw=3)
    x, y = df["RecourseAgent5production_ebitda"], df["RecourseAgent5production_longexposure"]
    ax.scatter(x, y, color='brown', alpha=0.7, s=10, label="Recourse Agent Stoch.")
    ax.scatter(np.mean(x), np.mean(y), color='brown', marker='x', s=200, lw=3)

    plt.xlabel("EBITDA (€ million)")
    plt.ylabel("Long Exposure [%]")
    plt.title("EBITDA vs Exposure")
    plt.legend()
    plt.savefig(f"documentation/{documentation_dir}/ebitda_vs_longexp.png")
    plt.close()

if documentation_dir == "ppa_only_results":
    df_ebitda = pd.DataFrame()
    df_optimals = pd.DataFrame()
    df_emissions = pd.DataFrame()
    df_emissions_optimal = pd.DataFrame()

    for name, r in results_dict.items():
        df_optimals[name] = r["Optimal Profit [€]"]/1e6
        df_emissions_optimal[name] = r["Scope 2 Emissions Optimal [tCO2/MWh]"]/3.6 * 1000
        df_ebitda[name] = r["EBITDA [€]"]/1e6
        df_emissions[name] = r["Scope 2 Emissions [tCO2/MWh]"]/3.6 * 1000
    dfs = [df_ebitda, df_emissions,]
    dfs_names = ["EBITDA [€ million]", r"Emissions [gCO$_2$/MJ]" ]
    scenario_names = ['Base Case', 'No Solar', 'High VRE']
    agent_names = ["PS II\nBS None\nNo Intraday\n",
                   "PS II\nBS None\nWith Intraday\n",
                   "PS II\nBS I\nWith Intraday\n",
                   ]
    xlabels = []
    xlabels_emissions = []
    for scen in scenario_names:
        xlabels_emissions += ["", scen, ""]
        xlabels += ["", scen, "", ""]
    
    # I want to construct a boxplot with df_ebitdas columns as different boxes, grouped by scenario and agent.
    # df_ebitdas columns should be placed at xticks [0,1,2,4,5,6,8,9,10] for 3 scenarios and 3 agents.
    # df_optimals columns should be placed at xticks [3,7,11] for 3 scenarios.
    x_ticks_ebitda = []
    for i in range(len(scenario_names)):
        for j in range(len(agent_names)):
            x_ticks_ebitda.append(i*4 + j)
    x_ticks_all = np.arange(12)
    x_ticks_opt = [3,7,11]
    ebitda_cols = df_ebitda.columns
    opt_cols = [df_optimals.columns[i] for i in [0,3,6]]

    fig, axs = plt.subplots(2, 1, figsize=(12,10))
    axs = axs.flatten()

    for ix in x_ticks_all:
        if ix in x_ticks_ebitda:
            jx = x_ticks_ebitda.index(ix)
            lbl = agent_names[jx] if jx<len(agents) else ''
            sns.boxplot(x=ix, y=df_ebitda[ebitda_cols[jx]].values, color=colors[jx], ax=axs[0], label=lbl, legend=None)
            sns.boxplot(x=ix, y=df_emissions[ebitda_cols[jx]].values, color=colors[jx], ax=axs[1], label="", legend=None)
        else:
            jx = x_ticks_opt.index(ix)
            lbl = 'Perfect\nForesight' if jx==0 else ''
            sns.boxplot(x=ix, y=df_optimals[opt_cols[jx]].values, color='black', ax=axs[0], label=lbl, legend=None)
            sns.boxplot(x=ix, y=df_emissions_optimal[opt_cols[jx]].values, color='black', ax=axs[1], label="", legend=None)
    axs[0].set_xticks(x_ticks_all)
    axs[0].set_xticklabels(xlabels, ha='left', fontweight='bold')
    axs[0].set_ylabel("EBITDA [€ million]")
    # sns.boxplot(df_emissions.values, palette=colors, ax=axs[1])
    # axs[1].set_xticks(np.arange(len(xlabels_emissions)))
    axs[1].set_xticks(x_ticks_all)
    # axs[1].set_xticklabels(xlabels_emissions, ha='center', fontweight='bold')
    axs[1].set_xticklabels(xlabels, ha='left', fontweight='bold')
    axs[1].set_ylabel(r"Emissions [gCO$_2$/MJ]")
    fig.legend(ncol=1, bbox_to_anchor=(0.89,0.5), loc='center')
    fig.tight_layout(rect=[0,0,0.8,1])
    plt.savefig(f"documentation/{documentation_dir}/ppa_only_boxplots.png")
    plt.close()

print("Done")