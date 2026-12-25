/** Give Starlight's scrollable semantic tables and code blocks keyboard access. */
export default function rehypeFocusableTables() {
  return (tree) => {
    function visit(node) {
      if (
        node.type === 'element' &&
        (node.tagName === 'table' || node.tagName === 'pre')
      ) {
        node.properties = { ...node.properties, tabIndex: 0 };
      }
      for (const child of node.children ?? []) visit(child);
    }
    visit(tree);
  };
}
