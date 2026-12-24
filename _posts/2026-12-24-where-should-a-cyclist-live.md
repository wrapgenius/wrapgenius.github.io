---
layout: post
title:  "Where Should a Cyclist Live?"
date:  2026-12-24
categories: cycling
author: marco viero
permalink: /:categories/:year/:month/:day/:title
---

<style>
.post-content table { width: 100%; margin: 0 0 1.5em; border-collapse: collapse; }
.post-content th, .post-content td { padding: 6px 12px 6px 0; text-align: left; border-bottom: 1px solid #e7e7e7; }
</style>

This blog has been about baseball so far. This post is about bicycles, but the habit is the same: take a question people settle by arguing, and see how far open data gets you.

The question is where the best places to live are, if what you care about is riding a road bike. Not the best places to visit, and not the most famous climbs. I mean the places where you can roll out of the garage on a Tuesday and have a good ride.

I built a model called cycling-utopia to answer it. [Part 1](#part-1-motivation-and-code) explains why, and walks through the code that matters. [Part 2](#part-2-results) covers California and Oregon. The interactive maps are at [marcoviero.com/cycling-utopia](https://www.marcoviero.com/cycling-utopia/).

# Part 1: Motivation and code

## The idea that didn't work

I started with a theory. Great places to ride share a kind of road that maps don't label, which I called the **quiet connector**. It has little traffic, but it goes somewhere. Main roads go somewhere and are miserable. Cul-de-sacs are lovely and go nowhere. Find the towns full of quiet connectors, I thought, and you've found the good riding.

So I tested it. I labeled roads as quiet connector, busy or dead end without seeing what the model thought of them. Then I compared its guesses with the dumbest rule available: residential streets are quiet connectors and nothing else is.

The dumb rule won. On the first 59 roads the two were too close to separate. After I adjusted the model and labeled 29 new roads, it scored 0.63 and the dumb rule 0.78, where 0.5 is guessing.

What worked better was to stop grading roads and grade **rides**. Pick a real front door, find the best rides that start there, and measure every kilometer of them, including the dull ones on the way out of town.

## How many cars is too many?

Everything starts with traffic. Bigger roads have published counts. Quiet roads, the ones that matter most here, mostly don't, so the model estimates them from the type of road and from how many car trips would naturally pass along it.

Traffic then becomes **effort**: how many quiet kilometers a kilometer feels like. An empty road has an effort of 1. A busy one has an effort of 5.

```python
felt = cars_per_day * np.where(s["bike_space"], rules.bike_space_factor, 1.0)
...
easy = np.where(bigger_in_town, rules.easy_max_town, rules.easy_max)
easy = np.minimum(easy, 0.99 * busy_min)
power = np.where(s["bike_space"], rules.speed_power_bike_space, rules.speed_power)
fast = np.maximum(s["car_mph"].to_numpy(float) / rules.calm_mph, 1) ** power
share = np.log(np.maximum(felt * fast, 1) / easy) / np.log(busy_min / easy)
self.effort = 1 + (rules.busy_effort - 1) * np.clip(share, 0, 1)
```

In words:

- A bike lane or shoulder halves the traffic you feel (`bike_space_factor`).
- Up to 5,000 cars a day feels as easy as an empty road. For streets bigger than residential in town, the limit is 1,500.
- Above that, effort climbs until it reaches 5 at 8,000 cars a day.
- Cars going faster than 35 mph count for more. Without a bike lane, 2,900 cars a day at 40 mph feel like 5,000 slow ones. At 55 mph, 800 do.

These numbers are judgments, not measurements. Traffic engineers have a published version of the same idea, Peter Furth's [Level of Traffic Stress](https://peterfurth.sites.northeastern.edu/files/2014/05/LTS-Tables-v2.2.pdf). Out in the country, mine is more lenient. On a two-lane road with a center line and no bike lane, at about 40 mph, his tables reach the most stressful class at 1,501 cars a day. My model calls the same road easy up to about 2,900. His are meant for everyone who might ride a bike. Mine is tuned to one person who already does.

## Finding a ride

You can't try every ride from a front door, because there are far too many. The trick is that a ride is a way out to some turning point, plus a way home. Find the best way from the door to *every* junction, and the best way back from every junction, and each junction becomes a candidate ride with its totals already added up.

"Best" depends on the mood you're in, so the search prices every road six ways, from "just get there" to "avoid dull and busy roads at almost any cost":

```python
# Ways to look for routes: how strongly to avoid dull roads, and the extra cost of a busy metre.
SEARCHES = ((None, 2), (0, 2), (0, 20), (3, 2), (3, 20), (10, 20))
```

Every way out is paired with every way home, and the bad combinations are thrown away:

```python
for i, going in enumerate(out):
    for j, coming in enumerate(back):
        total = dict(zip(MEASURES, (going + coming).T, strict=True))
        ok = np.flatnonzero(
            (total["length"] <= ride_m)
            & (total["length"] >= SHORTEST_RIDE * ride_m)
            & (total["busy"] <= self.riding.rules.busy_budget_m)
        )
```

The last condition comes straight from me: at most half a mile along busy roads, over the whole ride. If you can't get out of your neighborhood without breaking it, your house scores zero.

The most promising candidates are then traced street by street and measured exactly. The search can miss a good ride, so a score may be slightly low. But the ride behind it is always one you could go and do.

You can see the rule at work in some made-up towns I use as tests. All three are flat grids of main roads and quiet streets, 12 km across:

```python
for make in (quiet_mesh, arterial_grid, cul_de_sacs):
    town = make()
    finder = RideFinder(RidingNetwork(town, estimate_traffic(town)["middle"].to_numpy()))
    door = central_door(town)
    finder.prepare(np.array([door]), 33_000)
    best = finder.best_rides(door, 33_000)
    print(make.__name__, round(best[0].parts["quiet_riding"], 2) if best else "no ride")
```

```
quiet_mesh 0.83
arterial_grid no ride
cul_de_sacs no ride
```

In the first town, the quiet streets carry straight on across the main roads. In the second they never line up, and in the third they're dead ends. Those two have plenty of quiet streets and nowhere to go.

## Scoring a ride

Each ride gets five scores between 0 and 1:

| Ingredient | Weight | Scores 0 | Scores 1 |
| --- | --- | --- | --- |
| Quiet riding | 45 | feels twice as long as it is | every km feels like a quiet one |
| Climbing | 15 | 2 m per km and no real climb | 12 m per km and a 400 m climb |
| Scenery | 15 | bare or built up | trees over half the land, or 80% of it natural |
| Good weather | 15 | 120 good days a year, or a season with none | 300 good days, and no terrible season |
| Few stops | 10 | 3 stops per km | 1 every 5 km |

Then they're combined:

```python
def total_scores(parts: Mapping[str, np.ndarray], weights: Mapping[str, float] = WEIGHTS):
    """Weighted geometric mean, so one weak component costs more than in an average."""
    if set(parts) != set(weights):
        raise ValueError(f"components {sorted(parts)} don't match weights {sorted(weights)}")
    w = np.array([weights[name] for name in weights], dtype=float)
    logs = [np.log(np.maximum(parts[name], FLOOR)) for name in weights]
    return np.exp(sum(a * b for a, b in zip(w, logs, strict=True)) / w.sum())
```

A plain average would let sunshine make up for traffic. A geometric mean mostly doesn't: a weak spot drags everything down. That's how rides work too. Nobody comes home from an hour on a six-lane road and says that at least it was sunny.

One more rule handles rides that are fine on average but have a grim stretch. A kilometer is *miserable* if it's trafficky, or paved over with hardly a tree. The first 15% is free, because getting out of town is normal. After that, you pay:

```python
def misery_factor(miserable_share):
    """What a ride keeps of its score: all of it while no more than 15% of it is miserable."""
    return 1 - np.maximum(miserable_share - MISERY_ALLOWED, 0)
```

## One ride, start to finish

Here is the best short ride the model found from one junction on the Redwood City side of Woodside, California. It winds through the neighborhoods, crosses Cañada Road, climbs Kings Mountain Road and comes back down.

![A map of the ride, its five scores and its elevation profile](/assets/article_images/2026-12-24-where-should-a-cyclist-live/example-ride.png)

It's 33 km with 909 m of climbing, the longest climb gaining 459 m. The climbing and the weather get full marks. The rest is the price of starting in town:

- **Quiet riding, 0.88.** Kings Mountain Road counts as easy. About half of the loss comes from some 700 m along one busier road in town.
- **Scenery, 0.59.** The forest is wonderful, but it's less than half the ride.
- **Few stops, 0.59.** The model expects about 44 stops, only one of them on Kings Mountain Road. Many stop signs aren't on the map, so some of those are educated guesses.

About 11% of the ride is miserable, which is under the free 15%. Together that makes 0.83.

A home's score takes its best ride, with a little off if there's no good second or third choice. Short rides of up to 33 km count for 70%, and long ones of up to 77 km for 30%. A place gets the median of 30 random homes.

## "That's obviously wrong"

I'd like to say the rules came from first principles. They came from me looking at results and complaining.

Before there was a model, I rated five places from 1 to 10: Woodside 10, Atlanta and Pasadena 8, Portland 7, and the flat middle of the San Fernando Valley 3 at best. Then the versions began.

![Scores of the five places under each version of the rules. Each line starts when a place was first scored, and version 7 was never used to score one](/assets/article_images/2026-12-24-where-should-a-cyclist-live/versions.png)

**Version 1** counted how much quiet road you could reach, and it preferred the flat streets of Redwood City to the hills of Woodside next door. Any cyclist who has seen both would laugh. The mistake was averaging over every street nearby, when riders choose their roads. Version 2 fixed that.

**Version 2** then gave the San Fernando Valley 0.73. My reasons for rating it so low were heavy traffic, depressing scenery and stop signs, and the model had barely noticed them. That's when it started scoring whole rides, dull parts included.

And so on. Pasadena and Portland were kept out of it: the code refused to score them until I had frozen the rules at version 8. They then landed in the order I'd rated them, though one of the five conditions I'd set in advance failed. Portland scored higher than Atlanta on climbing.

**Version 9** came after I saw the California ranking, which is where Part 2 begins.

# Part 2: Results

> **DRAFT:** the numbers in this part marked "version 8" are superseded, and the gaps wait for the final version 9 runs.

## Five places

| Place | My rating | Score | Range, high to low traffic |
| --- | --- | --- | --- |
| Woodside | 10 | 0.88 | 0.66 to 0.91 |
| Atlanta | 8 | 0.60 | 0.57 to 0.74 |
| Pasadena | 8 | 0.49 | 0.37 to 0.65 |
| Portland | 7 | 0.49 | 0.45 to 0.55 |
| San Fernando Valley | 3 or lower | 0.33 | 0.22 to 0.44 |

> **GAP:** confirm these when version 9 is final.

Use the scores to rank places, not as marks out of ten. The order matches mine, but only just: Pasadena and Portland are tied. Pasadena scored 0.60 under version 8, and its fall comes from one road, Angeles Crest Highway. It's posted at 40 mph with no mapped shoulder, and carries about 3,150 cars a day. The limit for "easy" at that speed is about 2,900. One road, just over one line I drew, moved a whole city.

Woodside comes with a warning too. Under version 8 it scored 0.87 from 30 random homes. With 180 homes it was 0.78. The first draw was lucky. In a place where some homes back onto the hills and others onto a highway, which doors you knock on matters.

## California

To score a whole state, I cut it into hexagons 5 km across. All 4,439 with enough homes got a quick score from six homes each. The best were then scored again from 30 new homes.

The checks I had written down in advance didn't go smoothly:

- **The statewide data had to reproduce scores I already had.** It failed, because of Woodside's lucky draw. Using the same homes in both, the scores matched, so I replaced the check. I did that after seeing it fail, which you should know.
- **The quick pass wasn't supposed to lose good places.** I'd planned to keep the best 300 hexagons. That would have missed 7 of the 15 best places in a random sample, so I widened the cut to 450.
- **The ranking wasn't supposed to be a map of wealth.** This one passed. The correlation between score and household income was -0.20 across all hexagons, and -0.02 where at least 5,000 people live (version 8).

Then I looked at the winner. Among places where people actually live, the best cycling in California was in **Twentynine Palms**, in the Mojave Desert.

It isn't. From June to August, only 19% of days there are dry and below 95°F, against 92% around Woodside. But the model measured weather along the ride, which climbed to cooler land, and it only counted good days per year, so a brutal summer hardly showed. Version 9 measures weather at home and looks at the worst three months in a row:

```python
def weather_score(days_per_year, worst_season_share):
    """The year's good days, and the share of good days in its worst three months in a row."""
    return np.sqrt(rideable_days_score(days_per_year) * scale(worst_season_share, 0, 2 / 3))
```

It also added the penalty for fast traffic, which the model had been blind to.

> **GAP:** final California ranking and map (version 9), the top regions, where Twentynine Palms ends up, and the three checks repeated.

## Oregon

Oregon is a chance to try the rules somewhere new. It isn't a perfectly clean test, because Portland is one of my five rated places. I don't know the rest of the state well. Before any scoring, I wrote down that Grants Pass and Bend "seemed nice".

> **GAP:** Oregon ranking and map, with the ranks of Grants Pass and Bend.

## How much of this should you believe?

- **The rules were shaped by one rider's opinions.** Mine. When the model agrees with me, that isn't proof, because I kept changing it until it did.
- **It still can't spot a quiet connector** better than road type can. It ranks places. Don't use it to judge a single road.
- **Quiet roads are the least measured.** Their traffic is mostly estimated, which is why the scores come with a range.
- **It can't see** aggressive drivers, dogs, broken pavement nobody has mapped, or the Sunday crowds on a road that's empty on Tuesday.
- **It leaves out** air quality, wildfire smoke, house prices, and whether you'd want to live there for any other reason.
- **Roads stop at the state line**, so towns near a border may score too low.

The best test is one I can't run from a laptop. If you ride somewhere the model gets badly wrong, I'd like to hear about it. That's how it got this far.

## Data

Roads are © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors, under the Open Database License, downloaded from Geofabrik. Elevation is from USGS 3DEP. Tree canopy and land cover are from NLCD (MRLC). Weather is from gridMET. Traffic is from the FHWA's HPMS 2024, checked against City of Los Angeles counts. Caltrans counts helped set how far the estimated car trips reach. Population is from GHSL (European Commission, JRC). Income, used only as a check, is from the US Census Bureau.
