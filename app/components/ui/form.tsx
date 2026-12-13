"use client";

import * as React from "react";
import { mergeProps } from "@base-ui/react/merge-props";
import { useRender } from "@base-ui/react/use-render";
import {
  Controller,
  FormProvider,
  useFormContext,
  useFormState,
  type ControllerProps,
  type FieldPath,
  type FieldValues,
} from "react-hook-form";

import { cn } from "@/lib/utils";
import { Label } from "@/components/ui/label";

/* ─────────────────────────────────────────────────────────
 * FORM — shadcn's react-hook-form bindings, on Base UI
 *
 * Same parts and hook as shadcn (Form, FormField, FormItem, FormLabel,
 * FormControl, FormDescription, FormMessage, useFormField), styled like our
 * Field. FormControl uses Base UI's useRender instead of Radix Slot: it passes
 * id / aria-describedby / aria-invalid onto its single child, so controls pick
 * up the red halo on their own. FormMessage opens with a height morph and
 * keeps its last message while it closes, so an error never blinks out.
 * ───────────────────────────────────────────────────────── */

const Form = FormProvider;

type FormFieldContextValue<
  TFieldValues extends FieldValues = FieldValues,
  TName extends FieldPath<TFieldValues> = FieldPath<TFieldValues>,
> = {
  name: TName;
};

const FormFieldContext = React.createContext<FormFieldContextValue | null>(null);

const FormField = <
  TFieldValues extends FieldValues = FieldValues,
  TName extends FieldPath<TFieldValues> = FieldPath<TFieldValues>,
>({
  ...props
}: ControllerProps<TFieldValues, TName>) => {
  return (
    <FormFieldContext.Provider value={{ name: props.name }}>
      <Controller {...props} />
    </FormFieldContext.Provider>
  );
};

type FormItemContextValue = {
  id: string;
};

const FormItemContext = React.createContext<FormItemContextValue>({} as FormItemContextValue);

const useFormField = () => {
  const fieldContext = React.useContext(FormFieldContext);
  const itemContext = React.useContext(FormItemContext);
  const { getFieldState } = useFormContext();
  const formState = useFormState({ name: fieldContext?.name });

  if (!fieldContext) {
    throw new Error("useFormField should be used within <FormField>");
  }

  const fieldState = getFieldState(fieldContext.name, formState);
  const { id } = itemContext;

  return {
    id,
    name: fieldContext.name,
    formItemId: `${id}-form-item`,
    formDescriptionId: `${id}-form-item-description`,
    formMessageId: `${id}-form-item-message`,
    ...fieldState,
  };
};

function FormItem({ className, ...props }: React.ComponentProps<"div">) {
  const id = React.useId();

  return (
    <FormItemContext.Provider value={{ id }}>
      <div data-slot="form-item" className={cn("flex flex-col gap-2", className)} {...props} />
    </FormItemContext.Provider>
  );
}

/* Stays ink when invalid: the halo and the message already carry the error. */
function FormLabel({ className, ...props }: React.ComponentProps<typeof Label>) {
  const { error, formItemId } = useFormField();

  return (
    <Label
      data-slot="form-label"
      data-error={!!error}
      className={cn("leading-snug", className)}
      htmlFor={formItemId}
      {...props}
    />
  );
}

/* Renders its single child (or `render`) with the field's a11y wiring.
 * Unlike shadcn's Slot it doesn't stamp data-slot="form-control" on the child:
 * our controls keep their own data-slot, which InputGroup and Field style by. */
function FormControl({ children, render, ...props }: useRender.ComponentProps<"div">) {
  const { error, formItemId, formDescriptionId, formMessageId } = useFormField();
  const child = render ?? (React.isValidElement(children) ? children : undefined);

  return useRender({
    render: child,
    props: mergeProps<"div">(
      {
        id: formItemId,
        "aria-describedby": !error ? formDescriptionId : `${formDescriptionId} ${formMessageId}`,
        "aria-invalid": !!error,
      },
      child === children ? props : { ...props, children },
    ),
  });
}

function FormDescription({ className, ...props }: React.ComponentProps<"p">) {
  const { formDescriptionId } = useFormField();

  return (
    <p
      data-slot="form-description"
      id={formDescriptionId}
      className={cn("text-[12.5px] leading-normal text-ink-2", className)}
      {...props}
    />
  );
}

/* Always mounted: the row collapses (0fr) with a negative top margin that
 * cancels its parent's gap, then morphs open (1fr + fade, 180ms) when an error
 * arrives. While closing it keeps showing the last message. The parent must be
 * a flex column (FormItem is: grid gaps can't be cancelled by a margin). The
 * margin matches FormItem's gap-2; in a parent with another gap, set
 * `[--form-item-gap:4px]` on it. */
function FormMessage({ className, children, ...props }: React.ComponentProps<"p">) {
  const { error, formMessageId } = useFormField();
  const body = error ? String(error?.message ?? "") : children;
  const [last, setLast] = React.useState<React.ReactNode>(body);

  if (body && body !== last) setLast(body);

  const open = !!body;

  return (
    <div
      data-slot="form-message-row"
      data-open={open}
      aria-hidden={!open || undefined}
      className={cn(
        "grid min-w-0 transition-[grid-template-rows,opacity,margin-top] ease-out-strong",
        "data-[open=true]:grid-rows-[1fr] data-[open=true]:opacity-100 data-[open=true]:duration-180",
        "data-[open=false]:mt-[calc(var(--form-item-gap,0.5rem)*-1)] data-[open=false]:grid-rows-[0fr] data-[open=false]:opacity-0 data-[open=false]:duration-150",
      )}
    >
      <div className="min-h-0 overflow-hidden">
        <p
          data-slot="form-message"
          id={formMessageId}
          className={cn("text-[12.5px] leading-normal text-red", className)}
          {...props}
        >
          {body || last}
        </p>
      </div>
    </div>
  );
}

export { useFormField, Form, FormItem, FormLabel, FormControl, FormDescription, FormMessage, FormField };
