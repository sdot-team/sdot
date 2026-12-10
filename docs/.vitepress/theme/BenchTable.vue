<script setup>
// One table of the performance page ( `benchTables.js` ), filled from the files of `bench/page.py`. `table="setup"`: the
// hardware itself. The CPU columns come from the machine of `SOURCES.cpu`, the GPU ones from the cards of `SOURCES.gpu`, side
// by side ( one column per card, headed by its name ), then merged: one column per program and kind, `a / b / c`.
import { computed, ref } from 'vue'
import { TABLES } from './benchTables.js'
import { sources, envOf, hwOf, cpuName, gpuName, find } from './benchData.js'
import { TABS } from './perfTab.js'
import TabBar from './TabBar.vue'

const props = defineProps( { table: { type: String, required: true }, fixed: { type: String, default: null } } )
const chosen = ref( null )

const setup = computed( () => [ [ 'x86', 'cpu' ], [ 'arm', 'cpu' ], [ 'cuda', 'gpu' ] ].flatMap( ( [ t, kind ] ) => sources( t ).map( mach => {
  const hw = hwOf( mach, kind ), e = envOf( mach, kind )
  return { kind, name: kind === 'cpu' ? cpuName( hw ) : gpuName( hw ), cores: hw.physical_cores, ram: hw.ram_gb,
           host: cpuName( hw ), kernels: hw.kernels, date: e?.date, commit: e?.commit }
} ) ) )

// the x86 threads the cards are compared with ( 128 cores is not a usual machine )
const REF_THREADS = 64
const ratio = x => `×${ x >= 10 ? Math.round( x ) : x.toPrecision( 2 ) }`

const gridFor = tabId => {
  const t = TABLES[ props.table ]
  if ( !t ) return null
  // the tab's columns: the CPU ones of its machine ( x86, arm ), or the card ones, each once per card ( cuda ). A `calc` column
  // reads the CPU of the x86 tab too: the speed-up of a card is against it
  const onCards = tabId === 'cuda'
  const cpu = sources( onCards ? 'x86' : tabId )[ 0 ]
  const cols = []
  for ( const c of t.cols ) {
    const src = c.src ?? c.kind
    if ( ( src === 'gpu' ) !== onCards ) continue
    // a card column is compared with the CPU column of its group on REF_THREADS threads ( greyed, once ), each card then
    // giving its speed-up over it; a group with no CPU column ( a `calc` one ) is left as it is
    const rc = onCards && src === 'gpu' && !c.calc ? t.cols.find( q => q.kind === 'cpu' && q.group === c.group && q.m?.threads === 'cores' ) ?? t.cols.find( q => q.kind === 'cpu' && q.group === c.group ) : null
    const refOf = row => { if ( !rc || !cpu ) return null
      const m = rc.m.threads === 'cores' ? { ...rc.m, threads: REF_THREADS } : rc.m, run = find( cpu, 'cpu', row, m )
      return run ? ( rc.v ?? row.v )( run ) : null }
    if ( rc ) {
      const raws = t.rows.map( refOf )
      if ( raws.some( x => x != null ) )
        cols.push( { group: c.group ?? '', src: 'ref', label: `x86, ${ REF_THREADS } threads`, grey: true, merge: null,
                     cells: t.rows.map( ( row, j ) => ( { text: raws[ j ] == null ? null : ( rc.f ?? row.f )( raws[ j ] ), grey: true } ) ) } )
    }
    for ( const mach of src === 'cpu' ? [ cpu ].filter( Boolean ) : sources( 'cuda' ) ) {
      const get = ( kind, m, row ) => find( kind === 'cpu' ? cpu : mach, kind, row, m )
      const cell = row => {
        if ( c.calc ) return { text: c.calc( ( kind, m ) => get( kind, m, row ), row ) }
        const run = get( c.kind, c.m, row )
        if ( !run ) return { text: null }
        const raw = ( c.v ?? row.v )( run )
        const ref = refOf( row )
        return { text: ( c.f ?? row.f )( raw ), key: typeof c.best === 'function' ? c.best( raw ) : c.best ? raw : null,
                 ratio: typeof ref === 'number' && typeof raw === 'number' && raw > 0 ? ratio( ref / raw ) : null }
      }
      const cells = t.rows.map( cell )
      if ( cells.every( x => x.text == null ) ) continue
      const first = t.rows.map( row => c.kind && get( c.kind, c.m, row ) ).find( Boolean )
      const label = src === 'gpu' ? gpuName( hwOf( mach, 'gpu' ) ) : typeof c.label === 'function' ? c.label( first ) : c.label
      cols.push( { group: c.group ?? '', src, label, cells, merge: c.merge ?? ( src === 'gpu' && !rc ? `gpu ${ t.cols.indexOf( c ) }` : null ) } )
    }
  }
  // the shaded cells: per row and per kind, the smallest of the `best` columns
  t.rows.forEach( ( _, j ) => {
    for ( const src of [ 'cpu', 'gpu' ] ) {
      const cand = cols.filter( c => c.src === src && typeof c.cells[ j ].key === 'number' )
      if ( cand.length < 2 ) continue
      const min = Math.min( ...cand.map( c => c.cells[ j ].key ) )
      cand.filter( c => c.cells[ j ].key === min ).forEach( c => c.cells[ j ].best = true )
    }
  } )
  // the columns shown: consecutive ones of the same `merge` key in one, their values side by side
  const shown = []
  for ( const c of cols ) {
    const last = shown.at( -1 )
    if ( c.merge && last?.merge === c.merge && last.group === c.group ) last.parts.push( c )
    else shown.push( { group: c.group, merge: c.merge, parts: [ c ] } )
  }
  for ( const s of shown ) {
    const labels = s.parts.map( c => c.label ).join( ' / ' )
    s.label = s.merge === 'threads' ? `${ labels } thread${ labels === '1' ? '' : 's' }` : labels
    s.cells = t.rows.map( ( _, j ) => s.parts.map( c => c.cells[ j ] ) )
    s.grey = s.parts.every( c => c.grey )
  }
  const groups = []
  for ( const c of shown ) {
    if ( groups.length && groups.at( -1 ).head === c.group ) groups.at( -1 ).span++
    else groups.push( { head: c.group, span: 1 } )
  }
  // ( a table with no column for this tab is left out: a thread count has no card, a card no thread )
  const none = !t.cols.some( c => ( ( c.src ?? c.kind ) === 'gpu' ) === onCards )
  return { note: t.note, rows: t.rows, cols: shown, none, groups: groups.some( g => g.head ) ? groups : null }
}
// the tabs with something to show: a thread count has no card, a card no thread
const tabs = computed( () => TABS.filter( t => { const g = gridFor( t.id ); return g && !g.none && g.cols.length } ) )
const tab = computed( () => props.fixed ?? ( tabs.value.some( t => t.id === chosen.value ) ? chosen.value : tabs.value[ 0 ]?.id ) )
const grid = computed( () => tab.value ? gridFor( tab.value ) : null )
</script>

<template>
  <div v-if="table === 'setup'">
    <table v-if="setup.length">
      <thead><tr><th></th><th>hardware</th><th>cores</th><th>RAM</th><th>host CPU</th><th>kernels</th><th>measured</th><th>commit</th></tr></thead>
      <tbody>
        <tr v-for="( s, i ) in setup" :key="i">
          <td>{{ s.kind.toUpperCase() }}</td><td>{{ s.name }}</td><td>{{ s.kind === 'cpu' ? s.cores : '' }}</td>
          <td>{{ s.kind === 'cpu' && s.ram ? Math.round( s.ram ) + ' GB' : '' }}</td><td>{{ s.kind === 'gpu' ? s.host : '' }}</td>
          <td>{{ s.kernels }}</td><td>{{ s.date }}</td><td><code v-if="s.commit">{{ s.commit }}</code></td>
        </tr>
      </tbody>
    </table>
    <p v-else><em>No results yet: run <code>bench/page.py</code>.</em></p>
  </div>
  <div v-else-if="!grid"></div>
  <div v-else>
    <TabBar v-if="!fixed" :model-value="tab" :tabs="tabs" @update:model-value="chosen = $event" />
    <table v-if="grid.cols.length">
      <thead>
        <tr v-if="grid.groups"><th></th><th v-for="( g, i ) in grid.groups" :key="i" :colspan="g.span" class="group">{{ g.head }}</th></tr>
        <tr><th></th><th v-for="( c, i ) in grid.cols" :key="i" :class="{ grey: c.grey }">{{ c.label }}</th></tr>
      </thead>
      <tbody>
        <tr v-for="( row, j ) in grid.rows" :key="row.label">
          <td>{{ row.label }}</td>
          <td v-for="( c, i ) in grid.cols" :key="i" class="num"><template v-for="( p, k ) in c.cells[ j ]" :key="k"><span v-if="k" class="sep"> / </span><span :class="{ best: p.best, grey: p.grey }">{{ p.text ?? '–' }}</span><span v-if="p.ratio" class="ratio"> {{ p.ratio }}</span></template></td>
        </tr>
      </tbody>
    </table>
    <p v-else><em>No results yet for this table: run <code>bench/page.py</code>.</em></p>
    <p class="bench-note">{{ grid.note }}</p>
  </div>

</template>

<style scoped>
td.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
span.best { background: var( --vp-c-brand-soft ); border-radius: 3px; padding: 0 3px; }
span.sep { color: var( --vp-c-text-3 ); }
.grey { color: var( --vp-c-text-3 ); }
.ratio { margin-left: 0.4em; color: var( --vp-c-brand-1 ); font-size: .85em; }
th.group { text-align: center; }
.bench-note { font-size: 0.85em; color: var( --vp-c-text-2 ); margin-top: -0.5em; }
</style>
