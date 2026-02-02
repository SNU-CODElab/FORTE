import time

__ray_init_time__0 = time.perf_counter()

import ray
ray.init(
    _temp_dir="/tmp/modin_ray_tmp",
    num_cpus=16,
    _system_config={"local_fs_capacity_threshold": 0.99},
)

__ray_init_time__1 = time.perf_counter()
print(f"__RAY_INIT_TIME__:{__ray_init_time__1 - __ray_init_time__0}")

import modin.pandas as pd
import numpy as np 
from tqdm import tqdm

root_path = "/root/KaggleDatasets"
round_slots = pd.read_csv(root_path + '/MNCAATourneySlots.csv')

round_slots = round_slots[round_slots['Season'] == 2023]
round_slots = round_slots[round_slots['Slot'].str.contains('R')]

seeds = pd.read_csv(root_path + '/2024_tourney_seeds.csv')
seeds_m = seeds[seeds['Tournament'] == 'M']
seeds_w = seeds[seeds['Tournament'] == 'W']

preds = pd.read_csv(root_path + '/submission.csv') 
preds['ID'] = preds['ID'].str.split('_')

def prepare_data(seeds, preds):
    seed_dict = seeds.set_index('Seed')['TeamID'].to_dict()
    inverted_seed_dict = {value: key for key, value in seed_dict.items()}
    probas_dict = {}
    
    for teams, proba in zip(preds['ID'], preds['Pred']):
        team1, team2 = teams[1], teams[2]

        probas_dict.setdefault(team1, {})[team2] = proba
        probas_dict.setdefault(team2, {})[team1] = 1 - proba

    return seed_dict, inverted_seed_dict, probas_dict


def simulate(round_slots, seeds, inverted_seeds, probas, random_values, sim=True):
    winners = []
    slots = []

    for slot, strong, weak, random_val in zip(round_slots.Slot, round_slots.StrongSeed, round_slots.WeakSeed, random_values):
        team1, team2 = seeds[strong], seeds[weak]
        proba = probas[str(team1)][str(team2)]
            
        if sim:
            winner = team1 if random_val < proba else team2
        else:
            winner = [team1, team2][np.argmax([proba, 1-proba])]
            
        winners.append(winner)
        slots.append(slot)

        seeds[slot] = winner
    return [inverted_seeds[w] for w in winners], slots


def run_simulation(brackets=1, seeds=None, preds=None, round_slots=None, sim=True):
    seed_dict, inverted_seed_dict, probas_dict = prepare_data(seeds, preds)
    results = []
    bracket = []
    slots = []
    
    random_values = np.random.random(size=(brackets, len(round_slots)))

    for b in tqdm(range(1, brackets+1)):
        r, s = simulate(round_slots, seed_dict, inverted_seed_dict, probas_dict, random_values[b-1], sim)
        results.extend(r)
        bracket.extend([b] * len(r))
        slots.extend(s)

    result_df = pd.DataFrame({'Bracket': bracket, 'Slot': slots, 'Team': results})
    return result_df

n_brackets = 100000
result_m=run_simulation(brackets=n_brackets, seeds=seeds_m, preds=preds, round_slots=round_slots, sim=True)
result_m['Tournament'] = 'M'
result_w=run_simulation(brackets=n_brackets, seeds=seeds_w, preds=preds, round_slots=round_slots, sim=True)
result_w['Tournament'] = 'W'
submission = pd.concat([result_m, result_w])
submission.reset_index(inplace=True, drop=True)
submission.index.names = ['RowId']
