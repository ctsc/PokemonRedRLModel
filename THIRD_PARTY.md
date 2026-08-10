# Third-Party Materials

## map_data.json

`src/pokered_rl/data/map_data.json` is a hand-assembled table of Kanto map coordinate offsets used to
stitch per-map local coordinates into a single global frame. It is the only third-party file in this
repository; all code is original.

- Source: [PWhiddy/PokemonRedExperiments](https://github.com/PWhiddy/PokemonRedExperiments) (`v2/map_data.json`),
  which adapted it from [thatguy11325/pokemonred_puffer](https://github.com/thatguy11325/pokemonred_puffer).
- License: MIT

```
MIT License

Copyright (c) 2023 Peter Whidden

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Pokémon Red ROM

Not included in this repository and never committed (see `.gitignore`). The game is copyrighted by
Nintendo/Game Freak; the developer supplies their own legally obtained copy outside the repo at
`C:\ml\pokered\roms\PokemonRed.gb`.
