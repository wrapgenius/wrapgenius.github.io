---
layout: post
title:  "Where Should a Cyclist Live?"
date:  2026-12-24
categories: cycling
author: marco viero
image: /assets/article_images/2026-12-24-where-should-a-cyclist-live/map-page.png
image2: /assets/article_images/2026-12-24-where-should-a-cyclist-live/map-page-small.png
permalink: /:categories/:year/:month/:day/:title
---

I'm a dedicated cyclist, and have for a long time imagined using public tools like OpenStreetMap, traffic literature, and some common sense, to try and rank the best cities and towns for road cycling.  Part of this is motivated by my time in Redwood City, where I would regularly ride up Kings Mountain Road (personal KOM 36:16), and on good days ride down Old La Honda, wave at Neil Young's ranch on my way to the coast, and back up Tunitas Creek Road (just a killer climb)... and I've been chasing that wave ever since. The goal here is to figure out if RWC and surroundings really are unique, or if there's somewhere else I can go to get that same ride quality (but at a fraction of the cost). Not the best places to visit, and not the most famous climbs, but places where you can roll out of the garage and have a good ride.

Now Claude Code makes that easy to turn around in a couple of days! So over the holiday I built a model called `cycling-utopia` to figure this out. This post explains how it works, then shows what it finds in five states. The interactive maps are at [marcoviero.com/cycling-utopia](https://www.marcoviero.com/cycling-utopia/state.html){:target="_blank" rel="noopener"}, and all the code is on [GitHub](https://github.com/marcoviero/cycling-utopia){:target="_blank" rel="noopener"}. There are also maps for selected spots in Europe.  Note, this post was drafted with Claude and heavily edited by me.  Also note, this is in metric (sorry, I'm Canadian).

# Rides not Roads

I started by identifying qualities that make an area great: a dense network of quiet side streets that allow you to avoid the main arteries; a canopy of trees; rolling hills or sustained climbs; bike lanes when you need them; and weather that lets you get outside 9+ months of the year. Find the towns full of **quiet connectors**, I thought, and you've found the good riding.

But I quickly learned that simply compiling a list of good roads can miss the awful ones you have to ride through to reach them, and if you do that, a bad *ride* can score highly. E.g., the San Fernando Valley has great climbs within reach, and I'd still rate it 3 out of 10 at best. A full *ride* starting in the heart of the Valley leaves nothing out: it has to start at a front door, get to the good stuff, and somehow come back, so it counts every dull or nasty kilometer along the way. 

# The model

The model works in four steps:

1. **Roads.** Estimate the traffic on every road, and turn it into a cost for riding there.
2. **Rides.** From a front door, find the best rides out and back.
3. **Scores.** Score each ride on quiet, climbing, scenery, weather and stops.
4. **Places.** Combine the best rides into a score for the home, and take the median of 30 homes.

None of the scoring is machine learning. Every rule and weight is a number I chose, so tweaking them will change the results. Later I'll show how the model and my own intuition line up. 

## 1. What a road costs

Bigger roads have published traffic counts. Quiet roads, the ones that matter most here, mostly don't, so the model estimates them in two ways and keeps the higher number. The first way is a typical number for each type of road, in town and in the country. The [full list](https://github.com/marcoviero/cycling-utopia/blob/main/src/cycling_utopia/traffic.py){:target="_blank" rel="noopener"} has 20, from motorways to bike paths. These four are the ones that matter most for riding:

| Type of road | Low | Middle | High |
| --- | --- | --- | --- |
| Residential street in town | 150 | 500 | 1,500 |
| Collector street in town | 1,500 | 4,500 | 10,000 |
| Collector road in the country | 250 | 900 | 2,500 |
| Small country road | 50 | 250 | 900 |

*Cars per day. These are educated guesses, not counts. On 446 residential streets in Los Angeles, the median count was about 1,200: more than the middle guess, but inside the range.*

The second way of estimating traffic looks at what a road connects. The model sends imaginary car trips from where people live to other places nearby, by the fastest route, and counts how many pass along each road. A small road that is the main link between two towns gets a higher number than its type suggests. It's a rough guess: it ignores traffic jams, so it will miss streets that drivers only cut through at rush hour.

The scores use the middle number. I also score each place again with the high one, to see what happens if traffic is heavier than I think.

Next, the traffic becomes a cost, called **effort**. Each kilometer is multiplied by it: at an effort of 3, 1 km counts as 3 km of quiet road.

- **A bike lane or shoulder halves the cars.**
- **Fast cars count for more.** Above 35 mph, the number goes up steeply. Without a bike lane or shoulder, each car counts as 1.7 at 40 mph and as 6 at 55 mph.
- **Up to 5,000 cars a day there's no penalty**, so the effort is 1. From there it climbs to 5 at 8,000 cars, and stops. In town, on anything bigger than a residential street, it starts climbing at 1,500.

In code, `felt` is the number of cars after the bike lane rule, `easy` is where effort starts to climb and `busy_min` is 8,000:

```python
fast = np.maximum(s["car_mph"].to_numpy(float) / rules.calm_mph, 1) ** power
share = np.log(np.maximum(felt * fast, 1) / easy) / np.log(busy_min / easy)
self.effort = 1 + (rules.busy_effort - 1) * np.clip(share, 0, 1)
```

Take Angeles Crest Highway, above Pasadena. It has about 3,150 cars a day, a 40 mph limit and no mapped shoulder. Those count as about 5,400 cars, just over the limit, so each kilometer costs 1.6. With a shoulder it would cost 1. It's popular with cyclists, but I avoided it (great for motorcycling though!).

Finally, is the road paved? OpenStreetMap often doesn't say, especially in the country. So I trained a small model from the kind of road and what surrounds it, to use where no map or agency gives the surface. It only calls a road paved when it's fairly sure, and rides are limited to pavement. The American maps also have a version that allows gravel.

## 2. Finding a ride

There are far too many possible rides from a front door to try them all, so the model simplifies. It treats every ride as two halves: a way out to a turning point, and a way home, which can be a different road.

Any junction within range can be the turning point. Say it's the top of Kings Mountain Road. The model finds the best way there from the front door, and the best way back. Put together, they make one possible ride.

What makes this work is that finding the best way to one far-off junction also finds the best way to every junction closer in. So the model doesn't need a new search for each ride: one search covers every way out, and another covers every way home. The result is a long list of possible rides to compare, each with a known length, climbing, traffic and so on.

But "best" depends on the mood you're in. Some days you want the direct road, and other days you'd go well out of your way to avoid traffic. So the model runs both searches six times, each with a different idea of best, from "just get there" to "avoid dull and busy roads at almost any cost". Then it pairs every way out with every way home, and throws away the rides that are too long, too short or too busy:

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

The last condition comes from my aversion to busy roads: at most half a mile over the whole ride on roads with more than 8,000 cars a day. This is what catches neighborhoods that are quiet but boxed in. If the only way out is along a main road, you've used up the half mile before you get anywhere. A home with no way around that scores zero.

The best 150 candidates are then traced street by street and measured exactly. The search can miss a good ride, so a score may be slightly low. But every score comes from an actual route, not from an average of the roads nearby.

There is a catch: the best way home is often the way you came. The scores give no credit for a loop, but the rides listed on the map do favor them, so you'll see a loop first where there's a good one.

## 3. Scoring a ride

Each ride gets five scores between 0 and 1:

| Ingredient | Weight | Scores 0 | Scores 1 |
| --- | --- | --- | --- |
| Quiet riding | 45 | costs twice its length | costs no more than its length |
| Climbing | 15 | 2 m per km and no real climb | 12 m per km and a 400 m climb |
| Scenery | 15 | bare or built up | trees over half the land, or 80% of it natural |
| Good weather | 15 | 120 good days a year, or a season with none | 300 good days, and no terrible season |
| Few stops | 10 | 3 stops per km | 1 every 5 km |

Quiet riding is where the effort from step 1 comes in: it compares the ride's length with its cost. Crossing a busy road adds to the cost too.

Weather is measured at home. A good day is dry, averages above 4.5°C and stays below 35°C. The score looks at the whole year and also at the worst three months in a row, so a lovely spring doesn't hide a brutal summer or a wet winter. In Europe, a good day also needs an average wind below 22 km/h, because wind is no fun at all. The American scores leave wind out, because I didn't trust the wind data I had there:

```python
def weather_score(days_per_year, worst_season_share):
    """The year's good days, and the share of good days in its worst three months in a row."""
    return np.sqrt(rideable_days_score(days_per_year) * scale(worst_season_share, 0, 2 / 3))
```

The five are then combined as a weighted geometric mean:

```python
w = np.array([weights[name] for name in weights], dtype=float)
logs = [np.log(np.maximum(parts[name], FLOOR)) for name in weights]
return np.exp(sum(a * b for a, b in zip(w, logs, strict=True)) / w.sum())
```

A plain average would let sunshine make up for traffic; a geometric mean mostly doesn't: a weak spot drags everything down. That's how rides work too. Nobody comes home from an hour on a six-lane road and says that at least it was sunny.

One more rule handles rides that are fine on average but have a grim stretch. A kilometer is *miserable* if it's trafficky, or paved over with hardly a tree. The first 15% is free, because getting out of town is normal. After that, every extra 1% of the ride takes 1% off its score.

### One ride, start to finish

Here is the best short ride the model found from one junction on the Redwood City side of Woodside, California. It winds through the neighborhoods, crosses Cañada Road, climbs Kings Mountain Road and comes back down.

![A map of the ride, its five scores and its elevation profile](/assets/article_images/2026-12-24-where-should-a-cyclist-live/example-ride.png)

It's 33 km with 909 m of climbing, the longest climb gaining 459 m. The climbing and the weather get full marks. The rest is the price of starting in town:

- **Quiet riding, 0.88.** Kings Mountain Road counts as easy. About half of the loss comes from some 700 m along one busier road in town.
- **Scenery, 0.59.** The forest is wonderful, but it's less than half the ride.
- **Few stops, 0.59.** The model expects about 44 stops, only one of them on Kings Mountain Road. Many stop signs aren't on the map, so some of those are educated guesses.

About 11% of the ride is miserable, which is under the free 15%. Together that makes 0.83.

## 4. From rides to places

One great ride isn't enough, because riding the same road every day gets old. So the model looks for up to three rides from each home, each at least half different from the better ones. The home scores its best ride, and loses 10% if only one of the others is worth doing, or 20% if neither is:

```python
WORTH_RIDING = 0.70
VARIETY = (0.80, 0.90, 1.00)  # with 0, 1 or 2 other rides worth doing

def rides_score(values: list[float]) -> float:
    """One door's score at one ride length, from its different rides, best first."""
    if not values:
        return 0.0
    others = sum(value >= WORTH_RIDING for value in values[1:])
    return values[0] * VARIETY[min(others, len(VARIETY) - 1)]
```

It does this twice: for short rides of up to 33 km, which count for 70%, and for long ones of up to 77 km, which count for 30%. A place gets the median of 30 random homes.

To score a whole state, I cut it into hexagons 5 km across. Each gets a quick score from six homes, and the best are scored again in full from up to 30. Neighboring hexagons that rank high are joined into a region.

## Does it agree with me?

At the start I rated five places I'm familiar with from 1 to 10. Here they are beside the model's scores, also out of 10:

| Place | My rating | Model |
| --- | - | --- |
| Woodside | 10 | 8 |
| Atlanta | 8 | 5 |
| Pasadena | 8 | 4 |
| Portland | 7 | 4 |
| San Fernando Valley | 3 | 3 |

The order is about right, but the model is a much harsher judge than I am. The rules took eleven versions to settle, and I tweaked them when the results looked wrong to me, so I'd call this model *tuned* rather than trained.

# The results

These are the top places in each state, first among hexagons with at least 5,000 people, then anywhere with enough homes:

| State | Best where people live | If traffic is heavier | Best anywhere |
| --- | --- | --- | --- |
| California | Woodside, 9.3 | 6.4 | Monte Sereno, 9.9 |
| Georgia | Thomaston, 8.6 | 8.5 | Shiloh, 9.1 |
| Oregon | The Dalles, 7.8 | 7.2 | Brookings, 8.6 |
| Pennsylvania | Goldsboro, 7.4 | 7.3 | Bendersville, 7.9 |
| Washington | Canterwood, 7.0 | 4.1 | Lyle, 8.3 |

So is Woodside unique? Where people live, it does come out on top. But its lead depends on traffic being no worse than the model's middle guess, and Thomaston, Georgia, barely moves when traffic is heavier.

In Oregon, Pennsylvania and Washington, it's not the riding that is the problem, but the weather. During the worst three months at Oregon's top five places, only about 20 to 30% of days are good ones.

## California

In California, 3,652 hexagons have enough homes on paved roads, and 1,242 of those have at least 5,000 people.

![Two maps of California, one of hexagons with at least 5,000 people and one of every hexagon with homes, colored by score](/assets/article_images/2026-12-24-where-should-a-cyclist-live/california.png)

These are the best regions where people live:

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

The top few are too close for their exact order to mean much. Woodside loses 3 points if traffic is at the high end. Sebastopol loses about half of one. The "Typical hexagon" column highlights the variance of a small area; picking the right neighborhood matters just as much.

Beyond the Bay Area, the pattern is the Sierra foothills: Magalia, Lake Wildwood, Jackson, Mono Vista. If you don't need neighbors, the "everywhere" map is better still. The hills above Monte Sereno, Woodside and Stinson Beach all score 9.9.

## How much of this should you believe?

- **The rules were shaped by my own preferences.** E.g., some might disagree about Angeles Crest being too busy to count as a good ride.  But the code is public, so change it if that's you.
- **Woodside's lead depends on what I call easy traffic.** Traffic engineers have a published scale for this, Peter Furth's [Level of Traffic Stress](https://peterfurth.sites.northeastern.edu/files/2014/05/LTS-Tables-v2.2.pdf){:target="_blank" rel="noopener"}. He would put a two-lane, 40 mph country road in his most stressful class from 1,501 cars a day. I call it easy up to about 2,900. When I tried his number, Woodside fell from 8.4 to 5.8, while Atlanta only went from 5.5 to 5.3. I kept my limit, because Kings Mountain Road does feel empty to me. If it wouldn't to you, trust Woodside's score less.
- **Quiet roads are the least measured.** Their traffic is mostly estimated, which is why I show what happens if it's heavier.
- **Pavement is often a guess.** In tests, the model found 75% of the small paved country roads in California but only 40% in Oregon, so remote places may score too low.
- **It can't see** aggressive drivers, dogs (one almost got me in Texas), broken pavement nobody has mapped, or the Sunday crowds on a road that's empty on Tuesday. Think the Beltline in Atlanta (impossible on weekends), or a seaside town in summer.
- **It leaves out** air quality, wildfire, house prices, and whether you'd want to live there for any other reason. Magalia, second in California, burned along with Paradise in the 2018 Camp Fire. Nothing in the score knows that.
- **Roads stop at the state line**, so towns near a border may score too low.
- **Don't compare Europe with America yet.** The data is different, and only Europe counts wind. Even there, the wind map misses some of the windiest days.
- **Small towns can fall through the cracks.** "Where people live" means at least 5,000 people in one hexagon. Solvang has more than that, but the grid splits it three ways, so it only shows up on the "everywhere" map.

The best test is one I can't run from a laptop. If you ride somewhere the model gets badly wrong, I'd like to hear about it: [open an issue on GitHub](https://github.com/marcoviero/cycling-utopia/issues){:target="_blank" rel="noopener"}. That's how it got this far.

## Data

Roads are © [OpenStreetMap](https://www.openstreetmap.org/copyright){:target="_blank" rel="noopener"} contributors, under the Open Database License, downloaded from Geofabrik. Elevation is from USGS 3DEP. Tree canopy and land cover are from NLCD (MRLC). Road surfaces that OpenStreetMap doesn't give are partly from US Forest Service and Bureau of Land Management road files. Weather is from gridMET. Traffic is from the FHWA's HPMS 2024, checked against City of Los Angeles counts. Caltrans counts helped set how far the estimated car trips reach. Population is from GHSL (European Commission, JRC). Income, used only as a check, is from the US Census Bureau. The European maps use other sources, listed at the bottom of each map's page.

{% include table-style.html %}
