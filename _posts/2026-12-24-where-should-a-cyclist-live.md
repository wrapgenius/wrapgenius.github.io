---
layout: post
title:  "Where Should a Cyclist Live?"
date:  2026-12-24
categories: cycling
author: marco viero
permalink: /:categories/:year/:month/:day/:title
---

I'm a cyclist (lycra and all), and have for a long time imagined using public tools like OpenStreetMap, traffic literature, and some common sense to try and rank the best cities and towns for road cycling.  Part of this is motivated by my time in Redwood City, where I would regularly ride up Kings Mountain Road (personal KOM 36:55) --- which if you don't know, is the most magical road on the planet --- and on good days ride down Old La Honda, wave at Neil Young's ranch on my way to the coast, and back up Tunitas Creek Road (just a killer climb)... and I've been chasing that wave ever since. The goal here is to figure out if RWC and surroundings really are unique, or if there's somewhere I can go and get that same ride quality, but in a place that I'm not priced out of. Not the best places to visit, and not the most famous climbs, but places where you can roll out of the garage and have a good ride.

Now Claude Code makes that easy to turn around in a couple of days! So over the holiday I built a model called `cycling-utopia` to figure this out. [Part 1](#part-1-motivation-and-code) explains the method, and walks through the code that matters. [Part 2](#part-2-results) covers California and Oregon. The interactive maps are at [marcoviero.com/cycling-utopia](https://www.marcoviero.com/cycling-utopia/state.html).

# Part 1: Motivation and code

## Rides not Roads

I started by identifying qualities that make an area great: a dense network of quiet side streets that allow you to avoid the main arteries; a canopy of trees; rolling hills or sustained climbs; bike lanes when you need them; and weather that lets you get outside 9+ months of the year. Find the towns full of **quiet connectors**, I thought, and you've found the good riding.

The first version did roughly that. It added up the quiet roads within reach of a home, and averaged the climbing and scenery over all of it. But that method suffers from averaging a few good roads with the many more uninspiring ones you'd never take anyway. The second version scored only the *best* roads within reach, but that backfired by giving places like the San Fernando Valley, which I'd rate 3 out of 10 at best, scores closer to 7. While there are good roads within reach of the Valley, the trouble is everything you ride through to get to them. A list of just good roads leaves that out.

But a full *ride* doesn't. It has to start at a front door, get to the good stuff, and somehow come back, so it counts every dull or nasty kilometer along the way. So I stopped scoring **roads** and started scoring **rides**: pick a real front door, find the best rides from it, and score each one from start to finish. With that change, along with estimates for stop signs missing from the map, the Valley dropped to 4.

A ride is still made of roads, though. If the model mistakes a busy road for a quiet one, it will pick the wrong rides and score them incorrectly. So the quiet connectors still mattered: could the model tell them from other roads?

So I tested whether a computer could find them. I hand-labeled 88 roads as `quiet connector`, `busy` or `dead end` without seeing what the model thought of them. Then I tried three ways of picking out the quiet connectors from open data, and checked each against my labels:

- **By traffic:** any road with light traffic that isn't a dead end.
- **By usefulness:** a road with light traffic, not a dead end, that many of the easiest routes across the area pass along.
- **By road type:** every residential street. This is the bar to beat, because it takes no model at all.

| Method | First 59 roads | 29 new roads |
| --- | --- | --- |
| By traffic | 0.65 | 0.63 |
| By usefulness | 0.52 | not retested |
| By road type | 0.69 | 0.78 |

A score of 1 is perfect and 0.5 is guessing. It's the average of two shares: the quiet connectors a method finds, and the other roads it correctly rejects.

Neither method beat road type. On the first 59 roads, traffic came close, but it let through half of the roads I'd called busy. So I lowered the limit for light traffic in town from 5,000 cars a day to 1,500, and labeled 29 new roads to test the change fairly. It didn't help: now it rejected a third of my quiet connectors. These are small samples, so the exact scores are rough, but nothing here says the model can judge a single road better than its type does.

I think I was reacting to how a road looks. In the second set, all 5 roads I called busy had a yellow center line, against 4 of the 24 quiet connectors. Center lines are rarely recorded in OpenStreetMap, but bigger roads usually have them and residential streets usually don't.

So the model now uses both traffic and road type. In town, residential streets count as easy up to 5,000 cars a day, and bigger streets only up to 1,500. I had no unused labels left to test that combination, so trust the model to compare places, not to judge a single road.

## How many cars is too many?

Everything starts with traffic. Bigger roads have published counts. Quiet roads, the ones that matter most here, mostly don't, so the model estimates them from the type of road and from how many car trips would naturally pass along it.

The idea of estimating a range of car traffic numbers comes from the research. A [study of minor roads in England and Wales](https://arxiv.org/html/2510.18548v1) predicted ranges instead of single numbers, and 88% of real counts fell inside them. So every road here gets a low, middle and high estimate, and I check whether a place still scores well at the high one.

The model needs a way to say how much worse a busy road is than a quiet one, so I gave traffic a cost, called **effort**. Each kilometer is multiplied by it: at an effort of 3, 1 km counts as 3 km of quiet road. The numbers are my judgment, not measurements. They work in three steps:

1. **Count the cars.** A bike lane or shoulder halves them.
2. **Count fast cars for more.** Above 35 mph, the number goes up steeply. Without a bike lane or shoulder, each car counts as 1.7 at 40 mph and as 6 at 55 mph.
3. **Turn that number into effort.** Up to 5,000 cars a day there's no penalty, so the effort is 1. From there it climbs to 5 at 8,000 cars, and stops. In town, on anything bigger than a residential street, it starts climbing at 1,500.

Take Angeles Crest Highway, above Pasadena. It has about 3,150 cars a day, a 40 mph limit and no mapped shoulder. Those count as about 5,400 cars, just over the limit, so each kilometer costs 1.6.

In code, where `felt` is the number from step 1, `easy` is where effort starts to climb and `busy_min` is 8,000:

```python
fast = np.maximum(s["car_mph"].to_numpy(float) / rules.calm_mph, 1) ** power
share = np.log(np.maximum(felt * fast, 1) / easy) / np.log(busy_min / easy)
self.effort = 1 + (rules.busy_effort - 1) * np.clip(share, 0, 1)
```

Traffic engineers have a published version of the same idea, Peter Furth's [Level of Traffic Stress](https://peterfurth.sites.northeastern.edu/files/2014/05/LTS-Tables-v2.2.pdf). His scale runs from 1, suitable for children, to 4, acceptable only to the "strong and fearless". Out in the country, mine is more lenient. Take a two-lane road with a center line and no bike lane, where cars do about 40 mph. He rates it a 4 from 1,501 cars a day. My model calls it as easy as an empty road up to about 2,900.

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
| Quiet riding | 45 | costs twice its length | every km feels like a quiet one |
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

A home's score takes its best ride, with 10% off if there's only one other good ride, and 20% off if there's none. Short rides of up to 33 km count for 70%, and long ones of up to 77 km for 30%. A place gets the median of 30 random homes.

## "That's obviously wrong"

Before there was a model, I rated five places I'm familiar with from 1 to 10: Woodside 10, Atlanta and Pasadena 8, Portland 7, and the flat middle of the San Fernando Valley 3. Then I started iterating.

![Scores of the five places under each version of the rules. Each line starts when a place was first scored, and versions 7 and 10 were never used on these five](/assets/article_images/2026-12-24-where-should-a-cyclist-live/versions.png)

**Version 1** counted how much quiet road you could reach, and it preferred the flat streets of Redwood City to the hills of Woodside next door. Any cyclist who has seen both would laugh. The mistake was averaging over every street nearby, when most of those roads were noise. Version 2 fixed that.

**Version 2** then gave the San Fernando Valley a 7, because there are some great climbs in reach. However, so are heavy traffic, depressing scenery and stop signs, which is why I rated it so low, but the model had barely noticed them. That's when I transitioned to scoring whole rides, dull parts included.

And so on. Pasadena and Portland were kept out until I had frozen the rules at version 8. They then landed in the order I'd rated them, though Portland scored higher than Atlanta on climbing. I don't think so.

# Part 2: Results

## What changed after version 8

I had frozen the rules at version 8. Then I ran California, and first place, among places where people actually live, went to **Twentynine Palms**, in the Mojave Desert.

That's obviously crazy. From June to August, only 19% of days there are dry and below 95°F, against 92% around Woodside. And the wind! But the model measured the weather along the ride, which climbed to cooler land, and it only counted good days per year, so a brutal summer hardly showed. So I unfroze the rules and made three changes.

**Version 9** measures weather at home, and looks at the worst three months in a row:

```python
def weather_score(days_per_year, worst_season_share):
    """The year's good days, and the share of good days in its worst three months in a row."""
    return np.sqrt(rideable_days_score(days_per_year) * scale(worst_season_share, 0, 2 / 3))
```

It also added a penalty for fast cars, which the model had been blind to.

**Version 10** keeps rides on pavement. OpenStreetMap often doesn't say what a country road is made of, and I had been assuming asphalt. In Oregon, that sent people down logging roads. Now, where no map or agency gives the surface, the model estimates it from the kind of road and what surrounds it.

**Version 11** makes variety count twice as much, because riding the same good road every day gets old:

```python
WORTH_RIDING = 0.70
VARIETY = (0.80, 0.90, 1.00)  # with 0, 1 or 2 other rides worth doing
```

So how did it do?  Here are the five places I ranked and the model's estimates.

| Place | My rating | Model |
| --- | --- | --- |
| Woodside | 10 | 8 |
| Atlanta | 8 | 5 |
| Pasadena | 8 | 4 |
| Portland | 7 | 4 |
| San Fernando Valley | 3 at best | 3 |

The order is about right, but the model is a much harsher judge than I am. 

**Woodside** gets an 8 here and a 9 in the chart above. The chart uses 30 random homes per place, and that draw was lucky. This table uses 180 for Woodside and 60 for the rest. Woodside needs more because its homes split into two groups, one scoring 5 to 7 and the other 8 to 10, which goes to show it matters where you start.

**Pasadena** fell from 6 to 5 in version 9 because of one road, Angeles Crest Highway. It's posted at 40 mph with no mapped shoulder, and carries about 3,150 cars a day. The model's limit for "easy" on a road like that is about 2,900, so Angeles Crest just misses it, and many of Pasadena's best rides go that way. Version 11 then took it from 5 to 4, because Pasadena doesn't have enough different good rides.

## California

To score a whole state, I cut it into hexagons 5 km across. In California, 3,652 of them have enough homes on paved roads, and 1,242 of those have at least 5,000 people. Each got a quick score from six homes, and the best were scored again from 30.

![Two maps of California, one of hexagons with at least 5,000 people and one of every hexagon with homes, colored by score](/assets/article_images/2026-12-24-where-should-a-cyclist-live/california.png)

These are the best regions where people live. A region is a group of high-ranked hexagons that touch.

| Region | Best hexagon | If traffic is heavier | Typical hexagon | Hexagons |
| --- | --- | --- | --- | --- |
| Woodside, Los Gatos, Los Altos Hills | 9.3 | 6.4 | 6.4 | 37 |
| Magalia, Paradise | 9.2 | 9.3 | 7.9 | 3 |
| Mono Vista | 9.2 | 5.7 | 9.2 | 1 |
| Piedmont, Moraga, Berkeley | 9.0 | 7.3 | 6.6 | 32 |
| Livermore, Pleasanton | 9.0 | 8.0 | 6.6 | 7 |
| Sebastopol | 8.9 | 8.3 | 8.7 | 2 |
| Jackson | 8.8 | 6.5 | 8.8 | 1 |
| Lake Wildwood | 8.7 | 7.1 | 8.7 | 1 |

The top few are too close for their exact order to mean much. The third column matters more. Most traffic numbers are estimates, and it shows what happens if the real ones are at the high end. Woodside loses 3 points. Sebastopol loses about half of one.

Beyond the Bay Area, the pattern is the Sierra foothills: Magalia, Lake Wildwood, Jackson, Mono Vista. If you don't need neighbors, the "everywhere" map is better still. The hills above Monte Sereno, Woodside and Stinson Beach all score 9.9.

Twentynine Palms is now 162nd.


## Oregon

Oregon was a chance to try the rules somewhere I'm new to and don't know well. It has 860 hexagons with enough homes on paved roads, and 164 with at least 5,000 people.

![Two maps of Oregon, one of hexagons with at least 5,000 people and one of every hexagon with homes, colored by score](/assets/article_images/2026-12-24-where-should-a-cyclist-live/oregon.png)

| Region | Best hexagon | If traffic is heavier | Typical hexagon | Hexagons |
| --- | --- | --- | --- | --- |
| The Dalles, Chenoweth | 7.8 | 7.2 | 7.7 | 2 |
| Bethany, Rockcreek, Cedar Mill | 7.4 | 6.9 | 6.8 | 3 |
| Medford, Phoenix, Talent | 7.0 | 5.7 | 5.8 | 7 |
| St. Helens | 6.8 | 4.7 | 6.8 | 1 |
| Veneta | 6.8 | 6.7 | 6.8 | 1 |

The riding isn't the problem. All five get at least 9 for quiet roads. What holds them back is winter: in the worst three months, only about 20 to 30% of days are good ones.

Before any scoring, I suspected Grants Pass and Bend would score well because driving through they seemed nice. The model puts them 19th and 22nd of the 164, both at 6.0. Bend holds up if traffic is heavier. Grants Pass falls to 3.6.

Oregon also changes a lot if you'll ride **gravel**. Ashland goes to the top with 8.6, followed by Madras with 8.4. But the model charges nothing extra for gravel, and it doesn't hold back: the best short ride from Ashland's best hexagon is 28 km of gravel out of 32.


## How much of this should you believe?

- **The rules were shaped by one rider's opinions.** Mine. When the model agrees with me, that isn't proof, because I kept changing it until it did.
- **Woodside's lead depends on what I call easy traffic.** Furth would put a 40 mph country road in his most stressful class from 1,501 cars a day. I call it easy up to about 2,900. I tried his number: I lowered my limit until "easy" ended at 1,500 at that speed, and scored the same homes again, and Kings Mountain Road (i.e., paradise) went from feeling like an empty road to feeling 74% longer than it is. Woodside fell from 8.4 to 5.8, while Atlanta only went from 5.5 to 5.3, so a lead of 3 points shrank to half a point. I kept my limit, because that climb does feel empty to me. If it wouldn't to you, trust Woodside's score less.
- **It still can't spot a quiet connector** better than road type can. It ranks places. Don't use it to judge a single road.
- **Quiet roads are the least measured.** Their traffic is mostly estimated, which is why I show what happens if it's heavier.
- **Pavement is often a guess.** The model only calls a small country road paved when it's fairly sure. In tests, it found 75% of the paved ones in California but only 40% in Oregon, so remote places may score too low.
- **It can't see** aggressive drivers, dogs (one almost got me in Texas), broken pavement nobody has mapped, or the Sunday crowds on a road that's empty on Tuesday.
- **It leaves out** air quality, wildfire, house prices, and whether you'd want to live there for any other reason. Magalia, second in California, burned along with Paradise in the 2018 Camp Fire. Nothing in the score knows that.
- **Roads stop at the state line**, so towns near a border may score too low.

The best test is one I can't run from a laptop. If you ride somewhere the model gets badly wrong, I'd like to hear about it. That's how it got this far.

## Data

Roads are © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors, under the Open Database License, downloaded from Geofabrik. Elevation is from USGS 3DEP. Tree canopy and land cover are from NLCD (MRLC). Road surfaces that OpenStreetMap doesn't give are partly from US Forest Service and Bureau of Land Management road files. Weather is from gridMET. Traffic is from the FHWA's HPMS 2024, checked against City of Los Angeles counts. Caltrans counts helped set how far the estimated car trips reach. Population is from GHSL (European Commission, JRC). Income, used only as a check, is from the US Census Bureau.

{% include table-style.html %}
