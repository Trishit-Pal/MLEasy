import { short } from './format';
import { BOX_HEIGHT, BOX_WIDTH, layoutTree } from './treeLayout';
import { leafCount, type TreeNode } from '../../ml/tree';

type Props = {
  tree: TreeNode;
  /** the names of the two inputs, as they appear in the questions */
  inputNames: [string, string];
  /** for a tree that sorts into groups: the name of each group. Leave out for a tree that predicts a number. */
  groupNames?: string[];
  /** the ids of the nodes that one chosen point passes through; they are drawn with a thick border */
  path?: number[];
  ariaLabel: string;
};

const PADDING = 8;
const BAR_HEIGHT = 8;

/** A short name fits into a box; a long column name from a file is cut. */
const fit = (name: string) => (name.length > 9 ? `${name.slice(0, 8)}…` : name);

/** A drawing of a decision tree: one box for every question and every answer, joined by lines marked "yes" and "no". */
export function TreeDiagram({ tree, inputNames, groupNames, path = [], ariaLabel }: Props) {
  const layout = layoutTree(tree);
  const place = new Map(layout.nodes.map((item) => [item.node.id, item]));
  const onPath = new Set(path);
  const questions = layout.nodes.length - leafCount(tree);

  return (
    <div className="tree-diagram" role="img" tabIndex={0} aria-label={`${ariaLabel}. It has ${questions} ${questions === 1 ? 'question' : 'questions'} and ${leafCount(tree)} ${leafCount(tree) === 1 ? 'leaf' : 'leaves'}.`}>
      <svg width={layout.width + 2 * PADDING} height={layout.height + 2 * PADDING} viewBox={`${-PADDING} ${-PADDING} ${layout.width + 2 * PADDING} ${layout.height + 2 * PADDING}`}>
        {layout.edges.map((edge) => {
          const from = place.get(edge.from)!;
          const to = place.get(edge.to)!;
          const x1 = from.x + BOX_WIDTH / 2;
          const y1 = from.y + BOX_HEIGHT;
          const x2 = to.x + BOX_WIDTH / 2;
          const y2 = to.y;
          const isOnPath = onPath.has(edge.from) && onPath.has(edge.to);
          return (
            <g key={`${edge.from}-${edge.to}`} className={`tree-edge${isOnPath ? ' is-on-path' : ''}`}>
              <line x1={x1} y1={y1} x2={x2} y2={y2} />
              <text x={(x1 + x2) / 2 + (edge.label === 'yes' ? -6 : 6)} y={(y1 + y2) / 2} textAnchor={edge.label === 'yes' ? 'end' : 'start'} dominantBaseline="middle">
                {edge.label}
              </text>
            </g>
          );
        })}

        {layout.nodes.map(({ node, x, y }) => {
          const total = node.classCounts.reduce((sum, c) => sum + c, 0);
          let offset = 0;
          const answer = groupNames ? (groupNames[node.value] ?? `group ${node.value}`) : short(node.value);
          return (
            <g key={node.id} className={`tree-node tree-node--${node.kind}${onPath.has(node.id) ? ' is-on-path' : ''}`} transform={`translate(${x}, ${y})`}>
              <rect className="tree-box" width={BOX_WIDTH} height={BOX_HEIGHT} rx={6} />
              <text className="tree-title" x={BOX_WIDTH / 2} y={19} textAnchor="middle">
                {node.kind === 'split' ? `${fit(inputNames[node.feature])} ≤ ${short(node.threshold)} ?` : `→ ${fit(answer)}`}
              </text>
              <text className="tree-count" x={BOX_WIDTH / 2} y={37} textAnchor="middle">
                {node.count} {node.count === 1 ? 'point' : 'points'}
                {groupNames && total > 0 ? `: ${node.classCounts.map((c) => short(c)).join(' / ')}` : ''}
              </text>
              {groupNames &&
                total > 0 &&
                node.classCounts.map((count, group) => {
                  const width = ((BOX_WIDTH - 16) * count) / total;
                  const segment = <rect key={group} className={`tree-share series-${group}`} x={8 + offset} y={BOX_HEIGHT - BAR_HEIGHT - 8} width={width} height={BAR_HEIGHT} />;
                  offset += width;
                  return segment;
                })}
            </g>
          );
        })}
      </svg>
    </div>
  );
}
