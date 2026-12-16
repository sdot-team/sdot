import DefaultTheme from 'vitepress/theme'
import ExamplesGallery from './ExamplesGallery.vue'
import BenchTable from './BenchTable.vue'
import BenchChart from './BenchChart.vue'
import SceneView from './SceneView.vue'

export default {
  extends: DefaultTheme,
  enhanceApp( { app } ) {
    app.component( 'ExamplesGallery', ExamplesGallery )
    app.component( 'BenchTable', BenchTable )
    app.component( 'BenchChart', BenchChart )
    app.component( 'SceneView', SceneView )
  }
}
