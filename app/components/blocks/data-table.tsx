"use client";

import * as React from "react";
import {
  columnFacetingFeature,
  columnFilteringFeature,
  columnResizingFeature,
  columnSizingFeature,
  columnVisibilityFeature,
  constructFilterFn,
  createColumnHelper,
  createFacetedRowModel,
  createFacetedUniqueValues,
  createFilteredRowModel,
  createPaginatedRowModel,
  createSortedRowModel,
  filterFn_includesString,
  globalFilteringFeature,
  metaHelper,
  rowPaginationFeature,
  rowSelectionFeature,
  rowSortingFeature,
  sortFn_alphanumeric,
  sortFn_basic,
  sortFn_datetime,
  sortFn_text,
  tableFeatures,
  useTable,
  type Column,
  type ColumnDef,
  type ColumnSizingState,
  type Row,
  type RowData,
  type ReactTable,
  type TableOptions,
} from "@tanstack/react-table";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import {
  ArrowDown02Icon,
  ArrowLeft01Icon,
  ArrowLeftDoubleIcon,
  ArrowRight01Icon,
  ArrowRightDoubleIcon,
  ArrowUp02Icon,
  Cancel01Icon,
  MoreHorizontalIcon,
  PlusSignCircleIcon,
  Search01Icon,
  SlidersHorizontalIcon,
  Tick02Icon,
  UnfoldMoreIcon,
  ViewOffSlashIcon,
} from "@hugeicons/core-free-icons";

import { cn } from "@/lib/utils";
import { Button, buttonVariants } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import {
  Command,
  CommandEmpty,
  CommandGroup,
  CommandInput,
  CommandItem,
  CommandList,
  CommandSeparator,
} from "@/components/ui/command";
import {
  DropdownMenu,
  DropdownMenuCheckboxItem,
  DropdownMenuContent,
  DropdownMenuGroup,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { InputGroup, InputGroupAddon, InputGroupButton, InputGroupInput } from "@/components/ui/input-group";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { Status } from "@/components/ui/status";
import { TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";

/* ─────────────────────────────────────────────────────────
 * DATA TABLE
 * shadcn's data-table recipe (TanStack Table) in Beautiful UI's table
 * craft: FilterTable's grid lines and density, a sticky 12.5px ink-2
 * header, brand-tint selected rows, faceted filters with live counts,
 * and a quiet bulk-action bar that slides up in the footer when rows
 * are selected. The card eases to its new height as rows filter in
 * and out.
 *
 * Built on TanStack Table v9 (`useTable` + `tableFeatures`). Every part
 * is exported, so you can use <DataTable /> as-is or compose your own
 * layout from `useDataTable` and the pieces:
 *
 *   const table = useDataTable({ columns, data })
 *   <DataTableToolbar table={table} filters={[…]} />
 *   <DataTableView table={table} />
 *   <DataTablePagination table={table} />
 *
 * Facet columns need `filterFn: "faceted"` (value ∈ selected values).
 * Column `meta` takes { label, align: "end", headerClassName, cellClassName }.
 *
 * Resizable columns: pass `enableColumnResizing: true`. The grid keeps its
 * natural layout until the first drag, then measures every column and
 * switches to fixed widths, so nothing jumps under the pointer. Drag a
 * column's right edge, double-click it to fit the content, or focus it and
 * use the arrow keys. Widths live in `columnSizing` state; control it to
 * persist them. `enableResizing: false` or `minSize`/`maxSize` per column.
 *
 * Server-driven data: pass TanStack's own options (`manualPagination`,
 * `manualFiltering`, `manualSorting`, `rowCount`, controlled `state` and
 * `on…Change`) plus `loading`. Totals then come from `rowCount`, search
 * commits after a short pause, and facet counts come from each option's
 * `count` (a single page can't count them).
 * ───────────────────────────────────────────────────────── */

/* ── features ─────────────────────────────────────────── */

export type DataTableColumnMeta = {
  /** human title for the view menu and facet placeholders (defaults to the column id) */
  label?: string;
  /** "end" right-aligns the header and cells (numbers, money) */
  align?: "start" | "end";
  headerClassName?: string;
  cellClassName?: string;
};

/** keeps rows whose value is one of the selected facet values */
const filterFn_faceted = constructFilterFn({
  filter: (dataValue: unknown, filterValue: unknown[]) => filterValue.includes(dataValue),
  autoRemove: (filterValue: unknown) => !Array.isArray(filterValue) || filterValue.length === 0,
});

export const dataTableFeatures = tableFeatures({
  columnFilteringFeature,
  globalFilteringFeature,
  columnFacetingFeature,
  rowSortingFeature,
  rowPaginationFeature,
  rowSelectionFeature,
  columnVisibilityFeature,
  columnSizingFeature,
  columnResizingFeature,
  filteredRowModel: createFilteredRowModel(),
  facetedRowModel: createFacetedRowModel(),
  facetedUniqueValues: createFacetedUniqueValues(),
  sortedRowModel: createSortedRowModel(),
  paginatedRowModel: createPaginatedRowModel(),
  filterFns: { includesString: filterFn_includesString, faceted: filterFn_faceted },
  sortFns: { alphanumeric: sortFn_alphanumeric, text: sortFn_text, datetime: sortFn_datetime, basic: sortFn_basic },
  columnMeta: metaHelper<DataTableColumnMeta>(),
});

export type DataTableFeatures = typeof dataTableFeatures;
export type DataTableColumnDef<TData extends RowData, TValue = unknown> = ColumnDef<DataTableFeatures, TData, TValue>;
/** the React table instance returned by `useDataTable` */
export type DataTableInstance<TData extends RowData> = ReactTable<DataTableFeatures, TData>;
export type DataTableColumn<TData extends RowData, TValue = unknown> = Column<DataTableFeatures, TData, TValue>;
export type DataTableRow<TData extends RowData> = Row<DataTableFeatures, TData>;

/** a column helper bound to the data table's features:
 *  `const col = createDataTableColumnHelper<Batch>(); col.accessor("liters", {…})` */
export function createDataTableColumnHelper<TData extends RowData>() {
  return createColumnHelper<DataTableFeatures, TData>();
}

/* ── hook ─────────────────────────────────────────────── */

export type UseDataTableOptions<TData extends RowData, TValue = unknown> = Omit<
  TableOptions<DataTableFeatures, TData>,
  "features" | "columns"
> & {
  columns: ReadonlyArray<DataTableColumnDef<TData, TValue>>;
  /** initial rows per page (default 10) */
  pageSize?: number;
};

/* shift-click extends a checkbox selection across the visible order */
const isShiftEvent = (event: unknown) => Boolean((event as { shiftKey?: boolean } | null)?.shiftKey);

export function useDataTable<TData extends RowData, TValue = unknown>({
  columns,
  pageSize = 10,
  initialState,
  ...options
}: UseDataTableOptions<TData, TValue>) {
  return useTable({
    features: dataTableFeatures,
    columns: columns as ReadonlyArray<DataTableColumnDef<TData>>,
    globalFilterFn: "includesString",
    isRowRangeSelectionEvent: isShiftEvent,
    enableColumnResizing: false,
    ...options,
    initialState: { ...initialState, pagination: { pageIndex: 0, pageSize, ...initialState?.pagination } },
  });
}

/* ── select column ────────────────────────────────────── */

/** A checkbox column: the header selects the page (indeterminate when
 *  some are), rows toggle themselves; shift-click selects a range. */
export function getDataTableSelectColumn<TData extends RowData>(): DataTableColumnDef<TData> {
  return {
    id: "select",
    header: ({ table }) => {
      const all = table.getIsAllPageRowsSelected();
      return (
        <Checkbox
          aria-label="Select all rows on this page"
          checked={all}
          indeterminate={table.getIsSomePageRowsSelected() && !all}
          onCheckedChange={(checked) => table.toggleAllPageRowsSelected(checked)}
        />
      );
    },
    cell: ({ row }) => (
      <Checkbox
        aria-label="Select row"
        checked={row.getIsSelected()}
        /* keep shift-click from selecting the text between rows */
        onMouseDown={(event) => event.shiftKey && event.preventDefault()}
        disabled={!row.getCanSelect()}
        onCheckedChange={(checked, details) =>
          row.getToggleSelectedHandler()({
            target: { checked },
            shiftKey: (details.event as MouseEvent | undefined)?.shiftKey,
          })
        }
      />
    ),
    enableSorting: false,
    enableHiding: false,
    enableGlobalFilter: false,
    enableResizing: false,
    meta: { headerClassName: "w-10 pr-0 pl-3 [&>[role=checkbox]]:flex", cellClassName: "w-10 pr-0 pl-3 [&>[role=checkbox]]:flex" },
  };
}

/* ── column header ────────────────────────────────────── */

function columnLabel(column: { id: string; columnDef: { meta?: DataTableColumnMeta } }) {
  return column.columnDef.meta?.label ?? column.id;
}

export function DataTableColumnHeader<TData extends RowData, TValue>({
  column,
  title,
  className,
}: {
  column: DataTableColumn<TData, TValue>;
  title: string;
  className?: string;
}) {
  const end = column.columnDef.meta?.align === "end";
  if (!column.getCanSort() && !column.getCanHide()) {
    return <span className={cn("block truncate", end && "text-right", className)}>{title}</span>;
  }

  const sorted = column.getIsSorted();
  const sortIcon = sorted === "desc" ? ArrowDown02Icon : sorted === "asc" ? ArrowUp02Icon : UnfoldMoreIcon;

  return (
    <div className={cn("flex min-w-0", end && "justify-end", className)}>
      <DropdownMenu>
        <DropdownMenuTrigger
          data-slot="data-table-column-header"
          aria-label={`${title} column options`}
          className={cn(
            "group/sort -mx-2 inline-flex h-7 min-w-0 items-center gap-1 rounded-chip px-2 text-[12.5px] font-medium text-ink-2 outline-none select-none",
            "transition-colors duration-100 [@media(hover:hover)]:hover:bg-hover [@media(hover:hover)]:hover:text-ink data-popup-open:bg-hover data-popup-open:text-ink",
            "focus-visible:shadow-[0_0_0_1px_var(--brand),0_0_0_3px_var(--brand-tint)]",
            end && "flex-row-reverse",
          )}
        >
          <span className="truncate">{title}</span>
          <HugeiconsIcon
            icon={sortIcon}
            size={13}
            strokeWidth={2}
            className={cn(
              "shrink-0 transition-opacity duration-150",
              sorted
                ? "text-ink"
                : "text-ink-3 opacity-0 group-hover/sort:opacity-100 group-focus-visible/sort:opacity-100 group-data-popup-open/sort:opacity-100",
            )}
          />
        </DropdownMenuTrigger>
        <DropdownMenuContent align={end ? "end" : "start"} className="w-40">
          {column.getCanSort() && (
            <>
              <DropdownMenuItem onClick={() => column.toggleSorting(false)}>
                <HugeiconsIcon icon={ArrowUp02Icon} size={14} strokeWidth={2} />
                Ascending
                {sorted === "asc" && (
                  <HugeiconsIcon icon={Tick02Icon} size={14} strokeWidth={2.2} className="ml-auto text-ink" />
                )}
              </DropdownMenuItem>
              <DropdownMenuItem onClick={() => column.toggleSorting(true)}>
                <HugeiconsIcon icon={ArrowDown02Icon} size={14} strokeWidth={2} />
                Descending
                {sorted === "desc" && (
                  <HugeiconsIcon icon={Tick02Icon} size={14} strokeWidth={2.2} className="ml-auto text-ink" />
                )}
              </DropdownMenuItem>
              {sorted && (
                <DropdownMenuItem onClick={() => column.clearSorting()}>
                  <HugeiconsIcon icon={UnfoldMoreIcon} size={14} strokeWidth={2} />
                  Clear sort
                </DropdownMenuItem>
              )}
            </>
          )}
          {column.getCanSort() && column.getCanHide() && <DropdownMenuSeparator />}
          {column.getCanHide() && (
            <DropdownMenuItem onClick={() => column.toggleVisibility(false)}>
              <HugeiconsIcon icon={ViewOffSlashIcon} size={14} strokeWidth={2} />
              Hide column
            </DropdownMenuItem>
          )}
        </DropdownMenuContent>
      </DropdownMenu>
    </div>
  );
}

/* ── faceted filter ───────────────────────────────────── */

export type DataTableFilterOption = {
  label: string;
  value: string;
  /** a hugeicon shown before the label */
  icon?: IconSvgElement;
  /** a status dot color (any CSS color or var(--…)) */
  color?: string;
  /** rows with this value; required for counts when filtering is server-side */
  count?: number;
};

export type DataTableFilter = {
  /** column id; the column should use `filterFn: "faceted"` */
  column: string;
  title: string;
  options: DataTableFilterOption[];
};

export function DataTableFacetedFilter<TData extends RowData, TValue>({
  column,
  title,
  options,
  serverSide = false,
}: {
  column?: DataTableColumn<TData, TValue>;
  title: string;
  options: DataTableFilterOption[];
  /** filtering happens on the server: counts come only from `option.count` */
  serverSide?: boolean;
}) {
  const facets = serverSide ? undefined : column?.getFacetedUniqueValues();
  const selected = new Set((column?.getFilterValue() as string[] | undefined) ?? []);
  const chosen = options.filter((o) => selected.has(o.value));

  const toggle = (value: string) => {
    const next = new Set(selected);
    if (next.has(value)) next.delete(value);
    else next.add(value);
    column?.setFilterValue(next.size ? [...next] : undefined);
  };

  return (
    <Popover>
      <PopoverTrigger
        data-slot="data-table-faceted-filter"
        className={cn(buttonVariants({ variant: "secondary", size: "sm" }), "h-8 gap-1.5 px-3 font-medium text-ink-2 data-popup-open:text-ink hover:text-ink", chosen.length && "pr-1.5 text-ink")}
      >
        <HugeiconsIcon icon={PlusSignCircleIcon} size={14} strokeWidth={2} className="text-ink-3" />
        {title}
        {chosen.length > 0 && (
          <>
            <span aria-hidden className="mx-0.5 h-3.5 w-px bg-line-strong" />
            {chosen.length > 2 ? (
              <FacetToken>{chosen.length} selected</FacetToken>
            ) : (
              chosen.map((o) => <FacetToken key={o.value}>{o.label}</FacetToken>)
            )}
          </>
        )}
      </PopoverTrigger>
      <PopoverContent align="start" className="w-56 p-0">
        <Command>
          <CommandInput placeholder={title} />
          <CommandList className="max-h-72">
            <CommandEmpty>No matches</CommandEmpty>
            <CommandGroup>
              {options.map((option) => {
                const isSelected = selected.has(option.value);
                return (
                  <CommandItem
                    key={option.value}
                    value={option.label}
                    onSelect={() => toggle(option.value)}
                    data-checked={isSelected || undefined}
                  >
                    <span
                      aria-hidden
                      className={cn(
                        "flex size-4 shrink-0 items-center justify-center rounded-[5px] transition-[background-color,box-shadow] duration-150",
                        isSelected
                          ? "bg-ink text-canvas shadow-[inset_0_0_0_1.5px_var(--ink)]"
                          : "shadow-[inset_0_0_0_1.5px_var(--line-strong)]",
                      )}
                    >
                      <HugeiconsIcon
                        icon={Tick02Icon}
                        size={12}
                        strokeWidth={3}
                        className={cn(
                          "text-canvas! transition-[scale,opacity] duration-200 ease-out-strong",
                          isSelected ? "scale-100 opacity-100" : "scale-50 opacity-0",
                        )}
                      />
                    </span>
                    {option.color ? (
                      <Status color={option.color} className="text-ink">
                        {option.label}
                      </Status>
                    ) : (
                      <>
                        {option.icon && <HugeiconsIcon icon={option.icon} size={14} strokeWidth={2} />}
                        <span className="truncate">{option.label}</span>
                      </>
                    )}
                    {(option.count !== undefined || !serverSide) && (
                      <span className="ml-auto pl-2 text-[11.5px] text-ink-3 tabular-nums">
                        {option.count ?? facets?.get(option.value) ?? 0}
                      </span>
                    )}
                  </CommandItem>
                );
              })}
            </CommandGroup>
            {selected.size > 0 && (
              <>
                <CommandSeparator />
                <CommandGroup>
                  <CommandItem onSelect={() => column?.setFilterValue(undefined)} className="justify-center text-ink-2">
                    Clear filter
                  </CommandItem>
                </CommandGroup>
              </>
            )}
          </CommandList>
        </Command>
      </PopoverContent>
    </Popover>
  );
}

function FacetToken({ children }: { children: React.ReactNode }) {
  return (
    <span className="animate-pop-in rounded-full bg-hover px-1.5 py-px text-[11.5px] font-medium text-ink-2">
      {children}
    </span>
  );
}

/* ── view options ─────────────────────────────────────── */

export function DataTableViewOptions<TData extends RowData>({ table }: { table: DataTableInstance<TData> }) {
  const columns = table
    .getAllColumns()
    .filter((column) => typeof column.accessorFn !== "undefined" && column.getCanHide());

  return (
    <DropdownMenu>
      <DropdownMenuTrigger
        data-slot="data-table-view-options"
        className={cn(buttonVariants({ variant: "secondary", size: "sm" }), "h-8 gap-1.5 px-3 text-ink-2 hover:text-ink data-popup-open:text-ink")}
      >
        <HugeiconsIcon icon={SlidersHorizontalIcon} size={14} strokeWidth={2} className="text-ink-3" />
        View
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="w-auto min-w-44">
        <DropdownMenuGroup>
          <DropdownMenuLabel>Toggle columns</DropdownMenuLabel>
          {columns.map((column) => (
            <DropdownMenuCheckboxItem
              key={column.id}
              checked={column.getIsVisible()}
              onCheckedChange={(value) => column.toggleVisibility(!!value)}
              closeOnClick={false}
            >
              {columnLabel(column)}
            </DropdownMenuCheckboxItem>
          ))}
        </DropdownMenuGroup>
        {Object.keys(table.state.columnSizing).length > 0 && (
          <>
            <DropdownMenuSeparator />
            <DropdownMenuItem onClick={() => table.resetColumnSizing(true)}>Reset column widths</DropdownMenuItem>
          </>
        )}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

/* ── toolbar ──────────────────────────────────────────── */

export type DataTableToolbarProps<TData extends RowData> = {
  table: DataTableInstance<TData>;
  /** filter one column with the search box; omit to search every column */
  searchColumn?: string;
  searchPlaceholder?: string;
  filters?: DataTableFilter[];
  /** show the column visibility menu (default true) */
  viewOptions?: boolean;
  /** filters kept outside the table (e.g. a date range) are active; shows Reset */
  isFiltered?: boolean;
  /** called by Reset after the table's own filters are cleared, to clear external ones */
  onReset?: () => void;
  /** extra actions on the right, before View */
  children?: React.ReactNode;
  className?: string;
};

export function DataTableToolbar<TData extends RowData>({
  table,
  searchColumn,
  searchPlaceholder = "Search…",
  filters = [],
  viewOptions = true,
  isFiltered = false,
  onReset,
  children,
  className,
}: DataTableToolbarProps<TData>) {
  const searchCol = searchColumn ? table.getColumn(searchColumn) : undefined;
  const serverSide = Boolean(table.options.manualFiltering);
  const committed = String((searchCol ? searchCol.getFilterValue() : table.state.globalFilter) ?? "");
  const commit = (value: string) => {
    if (searchCol) searchCol.setFilterValue(value || undefined);
    else table.setGlobalFilter(value);
  };
  /* server-side search waits for a pause in typing; local search is instant */
  const [draft, setDraft] = React.useState<string | null>(null);
  const query = draft ?? committed;
  React.useEffect(() => {
    if (draft === null) return;
    const timer = setTimeout(() => {
      commit(draft);
      setDraft(null);
    }, 300);
    return () => clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- commit is rebuilt every render
  }, [draft]);
  const setQuery = (value: string) => {
    if (serverSide && value) setDraft(value);
    else {
      setDraft(null);
      commit(value);
    }
  };
  const filtered = isFiltered || table.state.columnFilters.length > 0 || Boolean(table.state.globalFilter);

  return (
    <div data-slot="data-table-toolbar" className={cn("flex flex-wrap items-center justify-between gap-2", className)}>
      <div className="flex min-w-0 flex-1 flex-wrap items-center gap-2">
        <InputGroup className="w-full sm:w-60">
          <InputGroupAddon>
            <HugeiconsIcon icon={Search01Icon} size={14} strokeWidth={2} />
          </InputGroupAddon>
          <InputGroupInput
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder={searchPlaceholder}
            aria-label={searchPlaceholder.replace(/…$/, "")}
          />
          {query && (
            <InputGroupAddon align="inline-end">
              <InputGroupButton size="icon-xs" aria-label="Clear search" onClick={() => setQuery("")} className="animate-fade-in rounded-full text-ink-3 hover:text-ink">
                <HugeiconsIcon icon={Cancel01Icon} size={12} strokeWidth={2.2} />
              </InputGroupButton>
            </InputGroupAddon>
          )}
        </InputGroup>
        {/* on phones the facets share one row that scrolls sideways under the search */}
        <div className="-mx-1 flex items-center gap-2 overflow-x-auto px-1 max-sm:w-[calc(100%+0.5rem)] sm:contents [scrollbar-width:none] [&>*]:shrink-0">
          {filters.map((filter) => {
            const column = table.getColumn(filter.column);
            return column ? (
              <DataTableFacetedFilter
                key={filter.column}
                column={column}
                title={filter.title}
                options={filter.options}
                serverSide={serverSide}
              />
            ) : null;
          })}
          {filtered && (
            <Button
              variant="quiet"
              size="sm"
              className="h-8 animate-fade-in gap-1 px-2.5 text-ink-2 hover:text-ink"
              onClick={() => {
                setDraft(null);
                table.resetColumnFilters(true);
                table.setGlobalFilter("");
                onReset?.();
              }}
            >
              Reset
              <HugeiconsIcon icon={Cancel01Icon} size={12} strokeWidth={2.2} />
            </Button>
          )}
        </div>
      </div>
      <div className="flex items-center gap-2">
        {children}
        {viewOptions && <DataTableViewOptions table={table} />}
      </div>
    </div>
  );
}

/* ── row actions ──────────────────────────────────────── */

/** The ⋯ menu for a row. Children are DropdownMenu items. */
export function DataTableRowActions({
  children,
  label = "Open row actions",
}: {
  children: React.ReactNode;
  label?: string;
}) {
  return (
    <DropdownMenu>
      <DropdownMenuTrigger
        data-slot="data-table-row-actions"
        render={<Button variant="quiet" size="icon-xs" aria-label={label} />}
        className="text-ink-3 hover:text-ink data-popup-open:text-ink"
      >
        <HugeiconsIcon icon={MoreHorizontalIcon} size={15} strokeWidth={2} />
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="w-auto min-w-44">
        {children}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

/* ── the grid ─────────────────────────────────────────── */

/* Controls inside a row (the select checkbox, the ⋯ menu, links, buttons)
 * do their own thing; they shouldn't also count as a row click. */
const ROW_INTERACTIVE =
  "button, a[href], input, select, textarea, label, [role=checkbox], [role=menuitem], [role=menuitemcheckbox], [role=menuitemradio], [role=menu], [role=button], [role=link], [contenteditable=true], [data-slot=data-table-row-actions]";

function isRowClick(event: React.MouseEvent<HTMLElement>) {
  const row = event.currentTarget;
  const target = event.target as Element;
  // React bubbles events from portals (menu items) through the tree; ignore those
  if (!(target instanceof Node) || !row.contains(target)) return false;
  const interactive = target.closest(ROW_INTERACTIVE);
  return !interactive || !row.contains(interactive) || interactive === row;
}

/* Follows its content's height with a short ease, so filtering and paging
 * resize the card smoothly instead of snapping. */
function useFollowHeight() {
  const [height, setHeight] = React.useState<number>();
  const ref = React.useCallback((node: HTMLDivElement | null) => {
    if (!node) return;
    const observer = new ResizeObserver(() => setHeight(node.offsetHeight));
    observer.observe(node);
    return () => observer.disconnect();
  }, []);
  return [ref, height] as const;
}

/* ── column resizing ──────────────────────────────────── */

const MIN_COLUMN_WIDTH = 56;
const MAX_COLUMN_WIDTH = 800;

function clampWidth<TData extends RowData>(column: DataTableColumn<TData>, width: number) {
  const min = column.columnDef.minSize ?? MIN_COLUMN_WIDTH;
  const max = column.columnDef.maxSize ?? MAX_COLUMN_WIDTH;
  return Math.round(Math.min(max, Math.max(min, width)));
}

/** each leaf header's rendered width, keyed by column id (unrounded: rounding
 *  down by half a pixel would clip content that fit exactly) */
function measureColumns(grid: HTMLTableElement): ColumnSizingState {
  const sizes: ColumnSizingState = {};
  for (const th of grid.querySelectorAll<HTMLElement>("thead th[data-column-id]")) {
    sizes[th.dataset.columnId!] = th.getBoundingClientRect().width;
  }
  return sizes;
}

/* The width a column's widest cell wants: each cell's content is cloned into
 * an unconstrained probe beside the grid, so clipped or wrapped content
 * reports its natural width. */
function measureContent(grid: HTMLTableElement, columnId: string) {
  const probe = document.createElement("div");
  probe.setAttribute("aria-hidden", "true");
  probe.style.cssText =
    "position:absolute;top:0;left:0;visibility:hidden;pointer-events:none;width:max-content;white-space:nowrap";
  grid.parentElement?.append(probe);
  let widest = 0;
  const id = CSS.escape(columnId);
  for (const cell of grid.querySelectorAll<HTMLElement>(`th[data-column-id="${id}"], td[data-column-id="${id}"]`)) {
    const style = getComputedStyle(cell);
    const box = document.createElement("div");
    box.style.cssText = `width:max-content;font:${style.font};padding:0 ${style.paddingRight} 0 ${style.paddingLeft}`;
    box.append(...Array.from(cell.childNodes, (node) => node.cloneNode(true)));
    probe.append(box);
    widest = Math.max(widest, box.getBoundingClientRect().width + parseFloat(style.borderRightWidth));
  }
  probe.remove();
  return Math.ceil(widest);
}

function ColumnResizeHandle<TData extends RowData>({
  table,
  column,
  gridRef,
}: {
  table: DataTableInstance<TData>;
  column: DataTableColumn<TData>;
  gridRef: React.RefObject<HTMLTableElement | null>;
}) {
  const [dragging, setDragging] = React.useState(false);
  const drag = React.useRef<{ startX: number; startWidth: number; sizes: ColumnSizingState; width: number } | null>(null);
  const label = columnLabel(column);

  /* every visible column gets a width the first time any is resized: until
   * then the grid lays itself out, after that it's fixed */
  const ensureSizes = () => {
    const current = table.state.columnSizing;
    const grid = gridRef.current;
    if (!grid || table.getVisibleLeafColumns().every((c) => c.id in current)) return current;
    const next = { ...measureColumns(grid), ...current };
    table.setColumnSizing(next);
    return next;
  };

  const commit = (width: number) => {
    const sizes = ensureSizes();
    table.setColumnSizing({ ...sizes, [column.id]: clampWidth(column, width) });
  };

  const end = () => {
    if (!drag.current) return;
    commit(drag.current.width);
    drag.current = null;
    setDragging(false);
    document.documentElement.style.removeProperty("cursor");
    document.body.style.removeProperty("user-select");
  };

  return (
    <div
      role="separator"
      aria-orientation="vertical"
      aria-label={`Resize ${label}`}
      aria-valuenow={column.id in table.state.columnSizing ? Math.round(column.getSize()) : undefined}
      aria-valuemin={column.columnDef.minSize ?? MIN_COLUMN_WIDTH}
      aria-valuemax={column.columnDef.maxSize ?? MAX_COLUMN_WIDTH}
      tabIndex={0}
      data-slot="data-table-resize-handle"
      data-resizing={dragging || undefined}
      onPointerDown={(event) => {
        if (event.button !== 0) return;
        event.preventDefault();
        const sizes = ensureSizes();
        event.currentTarget.setPointerCapture(event.pointerId);
        const width = sizes[column.id] ?? column.getSize();
        drag.current = { startX: event.clientX, startWidth: width, sizes, width };
        setDragging(true);
        document.documentElement.style.cursor = "col-resize";
        document.body.style.userSelect = "none";
      }}
      onPointerMove={(event) => {
        const state = drag.current;
        const grid = gridRef.current;
        if (!state || !grid) return;
        state.width = clampWidth(column, state.startWidth + event.clientX - state.startX);
        /* paint the drag on the <col> directly; state commits on release, so
         * rows don't re-render on every pointer move */
        const col = grid.querySelector<HTMLElement>(`col[data-column-id="${CSS.escape(column.id)}"]`);
        if (col) col.style.width = `${state.width}px`;
        grid.style.minWidth = `${gridWidth(table, { ...state.sizes, [column.id]: state.width })}px`;
      }}
      onPointerUp={end}
      onPointerCancel={end}
      onDoubleClick={() => gridRef.current && commit(measureContent(gridRef.current, column.id))}
      onKeyDown={(event) => {
        if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
        event.preventDefault();
        const step = (event.shiftKey ? 64 : 16) * (event.key === "ArrowLeft" ? -1 : 1);
        commit((table.state.columnSizing[column.id] ?? column.getSize()) + step);
      }}
      className="group/resize absolute inset-y-0 right-0 z-10 flex w-2 cursor-col-resize touch-none justify-end outline-none select-none [@media(pointer:coarse)]:hidden"
    >
      <span
        aria-hidden
        className={cn(
          "h-full w-px translate-x-px transition-colors duration-150",
          "group-hover/resize:bg-ink-3 group-focus-visible/resize:bg-brand group-data-resizing/resize:bg-brand",
        )}
      />
    </div>
  );
}

/** the fixed grid's natural width: every visible column at its size */
function gridWidth<TData extends RowData>(table: DataTableInstance<TData>, sizes: ColumnSizingState) {
  return table.getVisibleLeafColumns().reduce((sum, column) => sum + (sizes[column.id] ?? column.getSize()), 0);
}

/* Fixed widths rarely add up to the card: a spacer column after the last
 * resizable one takes the slack (zero when the grid overflows and scrolls),
 * keeping grid lines full-width and trailing controls (⋯) at the edge. It's
 * hidden from assistive tech in every row, so cell-to-header pairing holds. */
function spacerIndex<TData extends RowData>(columns: DataTableColumn<TData>[]) {
  let index = columns.length;
  while (index > 0 && !columns[index - 1]!.getCanResize()) index--;
  return index;
}

export type DataTableViewProps<TData extends RowData> = {
  table: DataTableInstance<TData>;
  /** cap the grid height; the header stays pinned while rows scroll */
  maxHeight?: number | string;
  emptyTitle?: string;
  emptyHint?: string;
  /** icon in the empty state (default: search) */
  emptyIcon?: IconSvgElement;
  /** ignores clicks on the row's own controls (checkbox, ⋯ menu, buttons, links) */
  onRowClick?: (row: DataTableRow<TData>) => void;
  /** external filters are active, so the empty state offers Clear filters */
  isFiltered?: boolean;
  /** called by Clear filters after the table's own filters are cleared */
  onReset?: () => void;
  /** data is on its way: skeleton rows at first, then the current rows dim until it lands */
  loading?: boolean;
  className?: string;
};

export function DataTableView<TData extends RowData>({
  table,
  maxHeight,
  emptyTitle = "No results found",
  emptyHint = "Adjust your search or filters to try again",
  emptyIcon = Search01Icon,
  onRowClick,
  isFiltered = false,
  onReset,
  loading = false,
  className,
}: DataTableViewProps<TData>) {
  const rows = table.getRowModel().rows;
  const columns = table.getVisibleLeafColumns();
  const columnCount = columns.length;
  const filtered = isFiltered || table.state.columnFilters.length > 0 || Boolean(table.state.globalFilter);

  const gridRef = React.useRef<HTMLTableElement>(null);
  const resizable = columns.some((column) => column.getCanResize());
  const fixed = resizable && Object.keys(table.state.columnSizing).length > 0;
  const spacerAt = fixed ? spacerIndex(columns) : -1;
  /* the spacer slots in among a row's cells; `cells` are in column order */
  const withSpacer = (cells: React.ReactNode[], spacer: React.ReactNode) =>
    spacerAt < 0 ? cells : [...cells.slice(0, spacerAt), spacer, ...cells.slice(spacerAt)];
  const spacerCell = <td key="spacer" aria-hidden className="border-b border-[var(--grid-line)] p-0" />;

  return (
    <div
      data-slot="data-table-view"
      className={cn("relative w-full overflow-auto overscroll-contain", className)}
      style={{ maxHeight, scrollbarWidth: "thin" }}
    >
      <table
        ref={gridRef}
        className={cn(
          "w-full border-separate border-spacing-0 text-[13px] text-ink",
          fixed && "table-fixed [&_td]:overflow-hidden [&_td]:text-ellipsis",
        )}
        style={fixed ? { minWidth: gridWidth(table, table.state.columnSizing) } : undefined}
      >
        {fixed && (
          <colgroup>
            {withSpacer(
              columns.map((column) => (
                <col key={column.id} data-column-id={column.id} style={{ width: column.getSize() }} />
              )),
              <col key="spacer" />,
            )}
          </colgroup>
        )}
        <TableHeader className="[&_tr]:border-0">
          {table.getHeaderGroups().map((headerGroup, groupIndex, groups) => (
            <TableRow key={headerGroup.id} className="border-0 hover:bg-transparent">
              {withSpacer(headerGroup.headers.map((header) => {
                const meta = header.column.columnDef.meta;
                const leaf = groupIndex === groups.length - 1;
                return (
                  <TableHead
                    key={header.id}
                    data-column-id={leaf ? header.column.id : undefined}
                    colSpan={header.colSpan}
                    aria-sort={
                      header.column.getIsSorted() === "asc"
                        ? "ascending"
                        : header.column.getIsSorted() === "desc"
                          ? "descending"
                          : undefined
                    }
                    className={cn(
                      "sticky top-0 z-10 border-b border-[var(--grid-line)] bg-surface",
                      meta?.align === "end" && "text-right",
                      meta?.headerClassName,
                    )}
                  >
                    {header.isPlaceholder ? null : <table.FlexRender header={header} />}
                    {leaf && header.column.getCanResize() && <ColumnResizeHandle table={table} column={header.column} gridRef={gridRef} />}
                  </TableHead>
                );
              }), <th key="spacer" aria-hidden className="sticky top-0 z-10 border-b border-[var(--grid-line)] bg-surface p-0" />)}
            </TableRow>
          ))}
        </TableHeader>
        <TableBody
          aria-busy={loading || undefined}
          className={cn(
            "transition-opacity duration-150 [&_tr:last-child>td]:border-b-0",
            loading && rows.length > 0 && "opacity-60",
          )}
        >
          {loading && !rows.length ? (
            Array.from({ length: Math.min(table.state.pagination.pageSize, 8) }, (_, i) => (
              <TableRow key={i} className="border-0 hover:bg-transparent [@media(hover:hover)]:hover:bg-transparent">
                {withSpacer(columns.map((column, c) => (
                  <TableCell
                    key={column.id}
                    className={cn("h-10 border-b border-[var(--grid-line)] py-0", column.columnDef.meta?.cellClassName)}
                  >
                    {column.id !== "select" && column.id !== "actions" && (
                      <Skeleton
                        className={cn("h-3 rounded-full", column.columnDef.meta?.align === "end" && "ml-auto")}
                        style={{ width: `${40 + ((i * 7 + c * 13) % 45)}%` }}
                      />
                    )}
                  </TableCell>
                )), spacerCell)}
              </TableRow>
            ))
          ) : rows.length ? (
            rows.map((row) => {
              const selected = row.getIsSelected();
              return (
                <TableRow
                  key={row.id}
                  data-state={selected ? "selected" : undefined}
                  onClick={onRowClick ? (event) => isRowClick(event) && onRowClick(row) : undefined}
                  className={cn(
                    "animate-fade-in border-0 [animation-duration:180ms]",
                    "data-[state=selected]:bg-brand-tint/40 [@media(hover:hover)]:data-[state=selected]:hover:bg-brand-tint/60",
                    onRowClick && "cursor-pointer",
                  )}
                >
                  {withSpacer(row.getVisibleCells().map((cell) => {
                    const meta = cell.column.columnDef.meta;
                    return (
                      <TableCell
                        key={cell.id}
                        data-column-id={cell.column.id}
                        className={cn(
                          "h-10 border-b border-[var(--grid-line)] py-0",
                          meta?.align === "end" && "text-right tabular-nums",
                          meta?.cellClassName,
                        )}
                      >
                        <table.FlexRender cell={cell} />
                      </TableCell>
                    );
                  }), spacerCell)}
                </TableRow>
              );
            })
          ) : (
            <TableRow className="border-0 hover:bg-transparent [@media(hover:hover)]:hover:bg-transparent">
              <TableCell colSpan={columnCount + (spacerAt < 0 ? 0 : 1)} className="border-0 p-0">
                <div
                  data-slot="data-table-empty"
                  className="flex flex-col items-center justify-center gap-1 px-4 py-12 animate-fade-in"
                >
                  <span className="mb-1.5 flex size-8 items-center justify-center rounded-control bg-inset text-ink-3 shadow-hairline">
                    <HugeiconsIcon icon={emptyIcon} size={15} strokeWidth={1.8} />
                  </span>
                  <span className="text-[13px] font-medium text-ink">{emptyTitle}</span>
                  <span className="text-[12px] text-ink-3">{emptyHint}</span>
                  {filtered && (
                    <Button
                      variant="secondary"
                      size="xs"
                      className="mt-2.5"
                      onClick={() => {
                        table.resetColumnFilters(true);
                        table.setGlobalFilter("");
                        onReset?.();
                      }}
                    >
                      Clear filters
                    </Button>
                  )}
                </div>
              </TableCell>
            </TableRow>
          )}
        </TableBody>
      </table>
    </div>
  );
}

/* ── bulk bar ─────────────────────────────────────────── */

/** The footer's left slot: a quiet row summary that gives way to a bulk
 *  action bar, sliding up, while rows are selected. */
export function DataTableBulkBar<TData extends RowData>({
  table,
  loading = false,
  children,
  className,
}: {
  table: DataTableInstance<TData>;
  /** data is on its way: the summary says so instead of "No rows" */
  loading?: boolean;
  /** bulk actions, e.g. <Button variant="quiet" size="xs">Export</Button> */
  children?: React.ReactNode;
  className?: string;
}) {
  const selectedCount = Object.keys(table.state.rowSelection).length;
  const total = table.getRowCount();
  const { pageIndex, pageSize } = table.state.pagination;
  const from = total === 0 ? 0 : pageIndex * pageSize + 1;
  const to = Math.min(total, (pageIndex + 1) * pageSize);
  const active = selectedCount > 0;

  /* keep the last count while the bar slides away */
  const lastCount = React.useRef(selectedCount);
  if (active) lastCount.current = selectedCount;
  const shownCount = active ? selectedCount : lastCount.current;

  const layer = "col-start-1 row-start-1 flex items-center transition-[translate,opacity] duration-300 ease-out-strong";

  return (
    <div data-slot="data-table-bulk-bar" className={cn("grid min-w-0 items-center overflow-hidden", className)}>
      <p
        aria-hidden={active}
        className={cn(
          layer,
          "text-[12.5px] text-ink-3 tabular-nums",
          active ? "pointer-events-none -translate-y-3 opacity-0" : "translate-y-0 opacity-100",
        )}
      >
        {total === 0 ? (loading ? "Loading…" : "No rows") : `Showing ${from}–${to} of ${total}`}
      </p>
      <div
        role="toolbar"
        aria-label="Bulk actions"
        inert={!active}
        className={cn(layer, "gap-1 whitespace-nowrap", active ? "translate-y-0 opacity-100" : "pointer-events-none translate-y-4 opacity-0")}
      >
        <span className="mr-1 inline-flex h-6 shrink-0 items-center whitespace-nowrap gap-1.5 rounded-full bg-ink pr-1 pl-2.5 text-[12px] font-medium text-canvas tabular-nums">
          {shownCount} selected
          <button
            type="button"
            aria-label="Clear selection"
            onClick={() => table.resetRowSelection(true)}
            className="flex size-4 items-center justify-center rounded-full text-canvas/70 transition-colors duration-100 hover:bg-canvas/15 hover:text-canvas"
          >
            <HugeiconsIcon icon={Cancel01Icon} size={10} strokeWidth={2.6} />
          </button>
        </span>
        {!table.options.manualPagination && !table.getIsAllRowsSelected() && table.getIsAllPageRowsSelected() && total > selectedCount && (
          <Button variant="quiet" size="xs" className="text-brand-ink" onClick={() => table.toggleAllRowsSelected(true)}>
            Select all {total}
          </Button>
        )}
        {children}
      </div>
    </div>
  );
}

/* ── pagination ───────────────────────────────────────── */

export function DataTablePagination<TData extends RowData>({
  table,
  pageSizes = [10, 20, 30, 50],
  controls = true,
  children,
  className,
}: {
  table: DataTableInstance<TData>;
  pageSizes?: number[];
  /** page size + page controls; off leaves just the left slot (summary / bulk bar) */
  controls?: boolean;
  /** left slot; defaults to the selection count */
  children?: React.ReactNode;
  className?: string;
}) {
  const { pageIndex, pageSize } = table.state.pagination;
  const pageCount = Math.max(1, table.getPageCount());
  /* while selecting, the page-size picker steps aside to give the bulk bar room */
  const selecting = Object.keys(table.state.rowSelection).length > 0;

  return (
    <div
      data-slot="data-table-pagination"
      className={cn("flex min-h-11 items-center justify-between gap-3 px-3 py-1.5", className)}
    >
      <div className="min-w-0 flex-1">
        {children ?? (
          <p className="text-[12.5px] text-ink-3 tabular-nums">
            {Object.keys(table.state.rowSelection).length} of {table.getRowCount()} row(s) selected
          </p>
        )}
      </div>
      {controls && (
        <div className="flex items-center gap-4">
          <div className={cn("hidden items-center gap-2", !selecting && "md:flex")}>
            <span className="text-[12.5px] text-ink-3">Rows per page</span>
            <Select
              value={pageSize}
              onValueChange={(value) => table.setPageSize(Number(value))}
              items={pageSizes.map((size) => ({ value: size, label: String(size) }))}
            >
              <SelectTrigger size="sm" className="w-16 tabular-nums" aria-label="Rows per page">
                <SelectValue />
              </SelectTrigger>
              <SelectContent side="top">
                {pageSizes.map((size) => (
                  <SelectItem key={size} value={size} className="tabular-nums">
                    {size}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
          <span className="text-[12.5px] whitespace-nowrap text-ink-3 tabular-nums">
            Page <span className="font-medium text-ink">{Math.min(pageIndex + 1, pageCount)}</span> of {pageCount}
          </span>
          <div className="flex items-center gap-1">
            <PageButton label="Go to first page" icon={ArrowLeftDoubleIcon} className="hidden sm:flex" disabled={!table.getCanPreviousPage()} onClick={() => table.firstPage()} />
            <PageButton label="Go to previous page" icon={ArrowLeft01Icon} disabled={!table.getCanPreviousPage()} onClick={() => table.previousPage()} />
            <PageButton label="Go to next page" icon={ArrowRight01Icon} disabled={!table.getCanNextPage()} onClick={() => table.nextPage()} />
            <PageButton label="Go to last page" icon={ArrowRightDoubleIcon} className="hidden sm:flex" disabled={!table.getCanNextPage()} onClick={() => table.lastPage()} />
          </div>
        </div>
      )}
    </div>
  );
}

function PageButton({
  label,
  icon,
  className,
  ...props
}: { label: string; icon: IconSvgElement } & Omit<React.ComponentProps<typeof Button>, "children">) {
  return (
    <Button variant="secondary" size="icon-sm" aria-label={label} className={cn("rounded-full", className)} {...props}>
      <HugeiconsIcon icon={icon} size={14} strokeWidth={2} />
    </Button>
  );
}

/* ── the assembled table ──────────────────────────────── */

export type DataTableProps<TData extends RowData, TValue = unknown> = UseDataTableOptions<TData, TValue> &
  Omit<DataTableToolbarProps<TData>, "table" | "children" | "className"> &
  Omit<DataTableViewProps<TData>, "table" | "className"> & {
    /** bulk actions for the selection; gets the selected rows and the table */
    bulkActions?: (rows: DataTableRow<TData>[], table: DataTableInstance<TData>) => React.ReactNode;
    /** extra toolbar actions (right side) */
    toolbarActions?: React.ReactNode;
    pageSizes?: number[];
    /** page controls in the footer: always, never, or "auto" (only when there's more than one page's worth) */
    pagination?: boolean | "auto";
    className?: string;
  };

export default function DataTable<TData extends RowData, TValue = unknown>({
  searchColumn,
  searchPlaceholder,
  filters,
  viewOptions,
  isFiltered,
  onReset,
  maxHeight,
  emptyTitle,
  emptyHint,
  onRowClick,
  bulkActions,
  toolbarActions,
  pageSizes,
  pagination = true,
  loading,
  emptyIcon,
  className,
  ...options
}: DataTableProps<TData, TValue>) {
  const table = useDataTable<TData, TValue>(options);
  const showControls =
    pagination === "auto" ? table.getRowCount() > Math.min(...(pageSizes ?? [10])) : pagination;
  const [measureRef, height] = useFollowHeight();

  return (
    <div data-slot="data-table" className={cn("flex w-full min-w-0 flex-col gap-3", className)}>
      <DataTableToolbar
        table={table}
        searchColumn={searchColumn}
        searchPlaceholder={searchPlaceholder}
        filters={filters}
        viewOptions={viewOptions}
        isFiltered={isFiltered}
        onReset={onReset}
      >
        {toolbarActions}
      </DataTableToolbar>
      <div className="overflow-hidden rounded-card bg-surface shadow-card">
        <div
          className="overflow-hidden transition-[height] duration-300 ease-out-strong"
          style={{ height }}
        >
          <div ref={measureRef}>
            <DataTableView
              table={table}
              maxHeight={maxHeight}
              emptyTitle={emptyTitle}
              emptyHint={emptyHint}
              emptyIcon={emptyIcon}
              onRowClick={onRowClick}
              isFiltered={isFiltered}
              onReset={onReset}
              loading={loading}
            />
          </div>
        </div>
        <DataTablePagination
          table={table}
          pageSizes={pageSizes}
          controls={showControls}
          className="border-t border-[var(--grid-line)]"
        >
          <DataTableBulkBar table={table} loading={loading}>
            {bulkActions?.(table.getSelectedRowModel().rows, table)}
          </DataTableBulkBar>
        </DataTablePagination>
      </div>
    </div>
  );
}

export { DataTable };
